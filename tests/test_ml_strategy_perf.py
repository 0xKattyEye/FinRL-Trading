"""Root-cause regression, zero-lookahead, and numerical parity tests for ml_strategy."""

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.strategies.base_strategy import StrategyConfig
from src.strategies.ml_strategy import MLStockSelectionStrategy, SectorNeutralMLStrategy


def _make_strategy(max_weight: float = 0.1, max_sector: float = 0.3) -> MLStockSelectionStrategy:
    return MLStockSelectionStrategy(
        SimpleNamespace(name="test_ml", max_weight_per_stock=max_weight, max_sector_weight=max_sector)
    )


def test_prepare_supervised_dataset_exact_parity_bool_and_inf_safety():
    rng = np.random.default_rng(17)
    n = 120
    f1 = rng.normal(0.0, 1.0, n)
    f2 = rng.normal(5.0, 2.0, n)
    f1[10] = np.inf
    f2[20] = np.nan
    const_col = np.full(n, 3.14)
    all_nan_col = np.full(n, np.nan)
    bool_col = np.arange(n) % 2 == 0
    y_ret = rng.normal(0.02, 0.05, n)
    y_ret[30] = np.inf
    y_ret[31] = -np.inf

    df = pd.DataFrame(
        {
            "gvkey": [f"S{i % 10}" for i in range(n)],
            "datadate": pd.date_range("2020-03-31", periods=n, freq="W"),
            "f1": f1,
            "f2": f2,
            "const_col": const_col,
            "all_nan_col": all_nan_col,
            "bool_flag": bool_col,
            "y_return": y_ret,
        }
    )

    strat = _make_strategy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X, y, dates = strat._prepare_supervised_dataset(df)

    assert list(X.columns) == ["f1", "f2"]
    assert len(X) == len(y) == len(dates) == n
    assert not X.isna().any().any()
    assert np.isnan(y.iloc[30]) and np.isnan(y.iloc[31])

    # Reference pandas median imputation parity
    ref_f1 = pd.Series(f1).replace([np.inf, -np.inf], np.nan)
    ref_f2 = pd.Series(f2).replace([np.inf, -np.inf], np.nan)
    ref_f1 = ref_f1.fillna(ref_f1.median())
    ref_f2 = ref_f2.fillna(ref_f2.median())
    np.testing.assert_allclose(X["f1"].to_numpy(), ref_f1.to_numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(X["f2"].to_numpy(), ref_f2.to_numpy(), rtol=0.0, atol=0.0)


def test_min_variance_weights_optimality_new_stock_resilience_and_boundaries():
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2023-01-02", periods=60)
    # 5 correlated assets + 1 newly listed stock missing first 50 days
    base = rng.normal(0.001, 0.015, len(dates))
    prices_rows = []
    for i in range(5):
        vol = 0.005 * (i + 1)
        rets = base * (0.4 + 0.1 * i) + rng.normal(0.0, vol, len(dates))
        px = 100.0 * np.cumprod(1.0 + rets)
        for d, p in zip(dates, px):
            prices_rows.append({"date": d, "tic": f"STK{i}", "close": p})
    # Newly listed stock only present in last 10 days
    for d, p in zip(dates[-10:], np.linspace(50.0, 55.0, 10)):
        prices_rows.append({"date": d, "tic": "NEW_IPO", "close": p})
    prices_df = pd.DataFrame(prices_rows)
    selected = ["STK0", "STK1", "STK2", "STK3", "STK4", "NEW_IPO", "MISSING_STK"]

    strat = _make_strategy()
    w_df = strat._compute_min_variance_weights(selected, prices_df, lookback_periods=60)
    w_map = dict(zip(w_df["gvkey"], w_df["weight"]))

    assert np.isclose(w_df["weight"].sum(), 1.0, atol=1e-9)
    assert (w_df["weight"] >= -1e-12).all()
    assert w_map["MISSING_STK"] == 0.0
    assert w_map["NEW_IPO"] == 0.0
    # Low-vol STK0 must receive substantially more weight than high-vol STK4
    assert w_map["STK0"] > w_map["STK4"]

    # Verify portfolio variance is <= equal-weight variance of STK0..STK4
    piv = prices_df[prices_df["tic"].isin(["STK0", "STK1", "STK2", "STK3", "STK4"])].pivot(
        index="date", columns="tic", values="close"
    )
    cov = piv.pct_change().dropna().cov().to_numpy()
    w_vec = np.array([w_map[f"STK{i}"] for i in range(5)])
    eq_vec = np.full(5, 0.2)
    assert float(w_vec @ cov @ w_vec) <= float(eq_vec @ cov @ eq_vec) + 1e-12

    # lookback_periods <= 0 safely falls back to equal weights
    eq_zero = strat._compute_min_variance_weights(selected, prices_df, lookback_periods=0)
    assert np.allclose(eq_zero["weight"].to_numpy(), np.full(len(selected), 1.0 / len(selected)))

    # Single valid stock returns 1.0 cleanly
    w_one = strat._compute_min_variance_weights(["STK0", "MISSING_STK"], prices_df[prices_df["tic"] == "STK0"], lookback_periods=60)
    w_one_map = dict(zip(w_one["gvkey"], w_one["weight"]))
    assert np.isclose(w_one_map["STK0"], 1.0) and w_one_map["MISSING_STK"] == 0.0


def test_rolling_single_date_fits_imputation_strictly_on_train_no_leakage():
    rng = np.random.default_rng(5)
    q_dates = pd.date_range("2020-03-31", periods=8, freq="QE")
    rows = []
    for q in q_dates:
        for s in range(25):
            rows.append(
                {
                    "gvkey": f"T{s:02d}",
                    "datadate": q,
                    "f1": float(rng.normal(1.0, 0.5)),
                    "f2": float(rng.normal(2.0, 0.5)),
                    "y_return": float(rng.normal(0.01, 0.03)) if q < q_dates[-1] else np.nan,
                }
            )
    df = pd.DataFrame(rows)
    # Inject NaN in training rows so train median matters
    df.loc[df.index[:5], "f1"] = np.nan

    # Extreme outlier on trade_date only: must NOT affect X_train/X_test scaling!
    df_mod = df.copy()
    df_mod.loc[df_mod["datadate"] == q_dates[-1], "f1"] = 1e9

    captured = []

    class _DummyModel:
        def fit(self, X, y):
            captured.append(X.copy())
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=np.float64)

    strat = _make_strategy()
    with patch.object(strat, "_build_candidate_models", return_value={"dummy": _DummyModel()}):
        strat._rolling_train_single_date(df, test_quarters=2)
        strat._rolling_train_single_date(df_mod, test_quarters=2)

    np.testing.assert_allclose(captured[0], captured[1], rtol=0.0, atol=0.0)


def test_rolling_min_variance_has_zero_lookahead_bias():
    rng = np.random.default_rng(21)
    q_dates = pd.date_range("2020-03-31", periods=12, freq="QE")
    rows = []
    for qi, q in enumerate(q_dates):
        for s in range(20):
            rows.append(
                {
                    "gvkey": f"T{s:02d}",
                    "datadate": q,
                    "f1": float(rng.normal(0.0, 1.0)),
                    "f2": float(rng.normal(0.0, 1.0)),
                    "adj_close_q": float(100.0 * (1.0 + 0.01 * qi + rng.normal(0.0, 0.03))),
                    "y_return": float(rng.normal(0.02, 0.04)) if qi < len(q_dates) - 1 else np.nan,
                }
            )
    fund_a = pd.DataFrame(rows)

    # Mutate future quarters ONLY (last 3 quarters) with wildly different adj_close_q
    fund_b = fund_a.copy()
    future_mask = fund_b["datadate"] >= q_dates[-3]
    fund_b.loc[future_mask, "adj_close_q"] *= 50.0

    # Deterministic rolling predictions where all 20 stocks are selected on each quarter
    pred_dates = q_dates[5:9]
    preds = pd.DataFrame(
        [
            {"date": d, "gvkey": f"T{s:02d}", "predicted_return": 0.05 + 0.001 * s}
            for d in pred_dates
            for s in range(20)
        ]
    )

    strat = _make_strategy(max_weight=1.0, max_sector=1.0)
    with patch.object(strat, "_rolling_train_all_date", return_value=preds):
        res_a = strat.generate_weights(
            {"fundamentals": fund_a},
            prediction_mode="rolling",
            weight_method="min_variance",
            lookback_periods=8,
            top_quantile=0.0,
        )
        res_b = strat.generate_weights(
            {"fundamentals": fund_b},
            prediction_mode="rolling",
            weight_method="min_variance",
            lookback_periods=8,
            top_quantile=0.0,
        )

    # Earlier dates (pred_dates[0], pred_dates[1]) must have IDENTICAL weights despite future mutation!
    early_a = res_a.weights[res_a.weights["date"].isin(pred_dates[:2])].sort_values(["date", "gvkey"]).reset_index(drop=True)
    early_b = res_b.weights[res_b.weights["date"].isin(pred_dates[:2])].sort_values(["date", "gvkey"]).reset_index(drop=True)
    np.testing.assert_allclose(
        early_a["weight"].to_numpy(),
        early_b["weight"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_sector_neutral_fallback_string_target_date_and_same_day_gap():
    rng = np.random.default_rng(33)
    q_dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2020-03-31", periods=8, freq="QE")]
    rows = []
    for qi, q in enumerate(q_dates):
        for s in range(25):
            rows.append(
                {
                    "gvkey": f"S{s:02d}",
                    "datadate": q,
                    "f1": float(rng.normal(0.0, 1.0)),
                    "f2": float(rng.normal(0.0, 1.0)),
                    "y_return": float(rng.normal(0.01, 0.03)) if qi < 7 else np.nan,
                }
            )
    fund_no_sec = pd.DataFrame(rows)

    class _DummyModel:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.linspace(0.01, 0.10, len(X))

    sec_strat = SectorNeutralMLStrategy(StrategyConfig(name="sec_test"))

    # 1. Missing sector column falls back cleanly to MLStockSelectionStrategy without TypeError
    with patch.object(sec_strat, "_build_candidate_models", return_value={"dummy": _DummyModel()}):
        res_fb = sec_strat.generate_weights(
            {"fundamentals": fund_no_sec},
            target_date=q_dates[-1],
            test_quarters=2,
            prediction_mode="single",
            weight_method="equal",
        )
    assert len(res_fb.weights) > 0
    assert "error" not in res_fb.metadata

    # 2. String datadate with target_date filter works without TypeError
    fund_with_sec = fund_no_sec.copy()
    fund_with_sec["sector"] = ["Tech" if i < 13 else "Health" for i in range(25)] * 8
    with patch.object(sec_strat, "_build_candidate_models", return_value={"dummy": _DummyModel()}):
        res_td = sec_strat.generate_weights(
            {"fundamentals": fund_with_sec},
            target_date=q_dates[-1],
            test_quarters=2,
            prediction_mode="single",
            weight_method="equal",
        )
    assert len(res_td.weights) > 0
    assert pd.Timestamp(res_td.metadata["trade_date"]) == pd.Timestamp(q_dates[-1])

    # 3. _adjust_predictions_by_same_day_gap handles zero previous price without RuntimeWarning
    strat = _make_strategy()
    pred_df = pd.DataFrame({"gvkey": ["AAPL", "MSFT"], "predicted_return": [0.05, 0.04]})
    px_df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-03"],
            "tic": ["AAPL", "AAPL", "MSFT", "MSFT"],
            "close": [0.0, 100.0, 200.0, 210.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adj, meta = strat._adjust_predictions_by_same_day_gap(pred_df, px_df, execution_date="2024-01-03")
    assert meta["confirm_mode"] == "today"
    assert np.isfinite(adj["predicted_return"]).all()
    # AAPL had 0.0 prev price -> realized_return 0.0 -> predicted_return unchanged; MSFT +5% -> -0.01
    assert np.isclose(adj.loc[adj["gvkey"] == "AAPL", "predicted_return"].iloc[0], 0.05)
    assert np.isclose(adj.loc[adj["gvkey"] == "MSFT", "predicted_return"].iloc[0], -0.01)
