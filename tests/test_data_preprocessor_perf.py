"""Numerical parity, root-cause regression, and boundary tests for data_preprocessor."""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.data_preprocessor import (
    DataPreprocessor,
    aggregate_daily_to_weekly,
    align_symbols_to_common_dates,
    get_data_as_of_date,
    load_daily_csv,
    validate_sufficient_history,
)
from src.strategies.adaptive_rotation.utils.calendar_utils import get_week_end_dates


def _reference_aggregate_daily_to_weekly(
    daily_df: pd.DataFrame,
    week_end_dates: pd.DatetimeIndex,
    method: str = "last_available",
) -> pd.DataFrame:
    """Reference O(T * W) implementation from master for exact parity checks."""
    weekly_df = pd.DataFrame(
        index=week_end_dates,
        columns=["open", "high", "low", "close", "volume"],
    )
    if method == "last_available":
        for i, week_end in enumerate(week_end_dates):
            week_monday = week_end - pd.Timedelta(days=week_end.weekday())
            if i == 0:
                week_start = week_monday
            else:
                prev_week_end = week_end_dates[i - 1]
                week_start = max(week_monday, prev_week_end + pd.Timedelta(days=1))
            week_data = daily_df[(daily_df.index >= week_start) & (daily_df.index <= week_end)]
            if not week_data.empty:
                weekly_df.loc[week_end, "open"] = week_data.iloc[0]["open"]
                weekly_df.loc[week_end, "high"] = week_data["high"].max()
                weekly_df.loc[week_end, "low"] = week_data["low"].min()
                weekly_df.loc[week_end, "close"] = week_data.iloc[-1]["close"]
                weekly_df.loc[week_end, "volume"] = week_data["volume"].sum()
    elif method == "strict":
        for week_end in week_end_dates:
            if week_end in daily_df.index and not isinstance(daily_df.loc[week_end], pd.DataFrame):
                weekly_df.loc[week_end] = daily_df.loc[week_end]
    return weekly_df.astype(float)


def _make_synthetic_daily(seed: int, start: str, periods: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=periods)
    base = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=periods))
    base = np.maximum(base, 10.0)
    return pd.DataFrame(
        {
            "open": base + rng.uniform(-0.5, 0.5, size=periods),
            "high": base + rng.uniform(0.5, 2.5, size=periods),
            "low": base - rng.uniform(0.5, 2.5, size=periods),
            "close": base + rng.uniform(-0.3, 0.3, size=periods),
            "volume": rng.integers(1_000, 100_000, size=periods).astype(np.float64),
        },
        index=dates,
    )


@pytest.mark.parametrize("method", ["last_available", "strict"])
def test_aggregate_daily_to_weekly_exact_parity(method):
    daily = _make_synthetic_daily(11, "2022-01-03", 400)
    week_ends = get_week_end_dates("2022-01-10", "2023-04-28")
    # Deliberately leave trailing daily rows past last week_end
    assert daily.index[-1] > week_ends[-1]

    snap = daily.copy()
    got = aggregate_daily_to_weekly(daily, week_ends, method=method)
    ref = _reference_aggregate_daily_to_weekly(daily, week_ends, method=method)

    pd.testing.assert_frame_equal(daily, snap)
    pd.testing.assert_index_equal(got.index, ref.index)
    assert list(got.columns) == list(ref.columns)
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), rtol=0.0, atol=0.0, equal_nan=True)


def test_aggregate_daily_to_weekly_gaps_nans_unsorted_and_mixed_resolutions():
    # Mix Sunday outlier bars, NaN OHLCV weeks, unsorted daily_df, unsorted week_ends, us vs ns dtype
    daily_dates = pd.bdate_range("2024-03-18", "2024-05-03").as_unit("us")
    daily = pd.DataFrame(
        {
            "open": np.arange(len(daily_dates), dtype=np.float64) + 100.0,
            "high": np.arange(len(daily_dates), dtype=np.float64) + 105.0,
            "low": np.arange(len(daily_dates), dtype=np.float64) + 95.0,
            "close": np.arange(len(daily_dates), dtype=np.float64) + 102.0,
            "volume": np.full(len(daily_dates), 100.0, dtype=np.float64),
        },
        index=daily_dates,
    )
    # Inject all-NaN volume on a non-empty week + Sunday outlier
    daily.loc[pd.Timestamp("2024-03-25"):pd.Timestamp("2024-03-28"), "volume"] = np.nan
    daily.loc[pd.Timestamp("2024-03-25"):pd.Timestamp("2024-03-28"), "high"] = np.nan
    sunday = pd.DataFrame(
        {"open": [999.0], "high": [999.0], "low": [999.0], "close": [999.0], "volume": [9999.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2024-03-31")]).as_unit("ns"),
    )
    combined = pd.concat([daily, sunday])
    # Shuffle daily rows to test unsorted daily_df handling
    shuffled = combined.sample(frac=1.0, random_state=7)

    week_ends = get_week_end_dates("2024-03-22", "2024-05-10").as_unit("ns")
    # Reference requires sorted daily_df
    ref = _reference_aggregate_daily_to_weekly(combined.sort_index(), week_ends, method="last_available")
    got = aggregate_daily_to_weekly(shuffled, week_ends, method="last_available")
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), rtol=0.0, atol=0.0, equal_nan=True)

    # Unsorted week_end_dates must produce identical values aligned to caller's index order
    rev_weeks = week_ends[::-1]
    got_rev = aggregate_daily_to_weekly(shuffled, rev_weeks, method="last_available")
    pd.testing.assert_index_equal(got_rev.index, rev_weeks)
    np.testing.assert_allclose(
        got_rev.iloc[::-1].to_numpy(),
        got.to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )

    # Empty inputs
    empty_weeks = pd.DatetimeIndex([])
    out_empty_w = aggregate_daily_to_weekly(combined, empty_weeks, method="last_available")
    assert out_empty_w.empty and list(out_empty_w.columns) == ["open", "high", "low", "close", "volume"]

    out_empty_d = aggregate_daily_to_weekly(combined.iloc[0:0], week_ends, method="last_available")
    assert len(out_empty_d) == len(week_ends) and out_empty_d.isna().all().all()


def test_aggregate_strict_handles_duplicate_timestamps_without_crashing():
    dates = pd.DatetimeIndex(["2024-01-05", "2024-01-05", "2024-01-12"])
    daily = pd.DataFrame(
        {
            "open": [100.0, 101.0, 110.0],
            "high": [102.0, 103.0, 112.0],
            "low": [99.0, 100.0, 109.0],
            "close": [101.5, 102.5, 111.5],
            "volume": [500.0, 600.0, 700.0],
        },
        index=dates,
    )
    week_ends = pd.DatetimeIndex(["2024-01-05", "2024-01-12", "2024-01-19"])
    got = aggregate_daily_to_weekly(daily, week_ends, method="strict")
    assert got.loc[pd.Timestamp("2024-01-05"), "close"] == 102.5
    assert got.loc[pd.Timestamp("2024-01-12"), "close"] == 111.5
    assert got.loc[pd.Timestamp("2024-01-19")].isna().all()


def test_align_symbols_to_common_dates_exact_parity_all_modes():
    rng = np.random.default_rng(23)
    base_dates = pd.bdate_range("2024-01-05", periods=30, freq="W-FRI")
    d1 = pd.DataFrame({"close": rng.uniform(50, 150, 25)}, index=base_dates[:25])
    d2 = pd.DataFrame({"close": rng.uniform(50, 150, 28)}, index=base_dates[2:30])
    d3 = pd.DataFrame({"close": rng.uniform(50, 150, 20)}, index=base_dates[5:25])
    data = {"A": d1, "B": d2, "C": d3}

    # Forward fill
    aligned_fwd, dates_fwd = align_symbols_to_common_dates(data, fill_method="forward", max_fill_gaps=2)
    expected_dates = pd.DatetimeIndex(base_dates)
    pd.testing.assert_index_equal(dates_fwd, expected_dates, check_freq=False)
    for sym, orig in data.items():
        pd.testing.assert_frame_equal(aligned_fwd[sym], orig.reindex(expected_dates).ffill(limit=2), check_freq=False)

    # Drop
    aligned_drop, dates_drop = align_symbols_to_common_dates(data, fill_method="drop")
    expected_drop = pd.DatetimeIndex(base_dates[5:25])
    pd.testing.assert_index_equal(dates_drop, expected_drop, check_freq=False)
    for sym, orig in data.items():
        pd.testing.assert_frame_equal(aligned_drop[sym], orig.reindex(expected_drop), check_freq=False)

    # Invalid fill_method fails fast
    with pytest.raises(ValueError, match="Invalid fill_method"):
        align_symbols_to_common_dates(data, fill_method="bogus")


def test_get_data_as_of_validate_history_and_weekly_returns_edge_cases():
    rng = np.random.default_rng(31)
    dates = pd.date_range("2023-01-06", periods=120, freq="W-FRI")
    data = {
        f"S{i}": pd.DataFrame(
            {
                "close": np.concatenate([[0.0], 50.0 + np.cumsum(rng.normal(0.1, 1.0, 119))]),
                "volume": rng.integers(100, 1000, 120).astype(float),
            },
            index=dates,
        )
        for i in range(6)
    }

    as_of = dates[80]
    # Point-in-time slice with lookback & tz-aware timestamp
    as_of_utc = as_of.tz_localize("UTC")
    s_inc = get_data_as_of_date(data, as_of_utc, lookback_periods=12, include_as_of_date=True)
    s_exc = get_data_as_of_date(data, as_of_utc, lookback_periods=12, include_as_of_date=False)
    for sym, df in data.items():
        pd.testing.assert_frame_equal(s_inc[sym], df.iloc[69:81])
        pd.testing.assert_frame_equal(s_exc[sym], df.iloc[68:80])
        # Mutating slice does not corrupt original DataFrame
        s_inc[sym].iloc[0, 0] = -999999.0
        assert df.iloc[69, 0] != -999999.0

    # validate_sufficient_history exact counts
    ok, missing = validate_sufficient_history(data, min_periods=81, as_of_date=as_of)
    assert ok and missing == []
    ok2, missing2 = validate_sufficient_history(data, min_periods=82, as_of_date=as_of)
    assert not ok2 and set(missing2) == set(data.keys())

    # DataPreprocessor.has_sufficient_history(min_weeks=0) must honor 0 (not falsy fallback)
    prep = object.__new__(DataPreprocessor)
    prep.daily_data = data
    prep.weekly_data = data
    prep.common_dates = dates

    class _Hist:
        minimum_history_weeks = 50

    class _Cfg:
        history = _Hist()

    prep.config = _Cfg()
    assert prep.has_sufficient_history(dates[2], min_weeks=0) is True
    assert prep.has_sufficient_history(dates[2], min_weeks=None) is False

    # get_daily_data_as_of exact slice
    daily_c = prep.get_daily_data_as_of(dates[10], symbols=["S0", "MISSING"])
    pd.testing.assert_series_equal(daily_c["S0"], data["S0"].iloc[:11]["close"])

    # get_weekly_returns exact parity (including zero close -> inf without warnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r1 = prep.get_weekly_returns(as_of_date=dates[50], lookback_periods=10)["S0"]
        r2 = prep.get_weekly_returns(lookback_periods=10)["S0"]
    ref_full = data["S0"]["close"].pct_change()
    pd.testing.assert_series_equal(r1, ref_full.iloc[41:51], check_freq=False)
    pd.testing.assert_series_equal(r2, ref_full.iloc[-10:], check_freq=False)
    r_zero = prep.get_weekly_returns(as_of_date=dates[1], lookback_periods=1)["S0"]
    assert np.isposinf(r_zero.iloc[0])

    # Empty common_dates raises RuntimeError
    prep.common_dates = pd.DatetimeIndex([])
    with pytest.raises(RuntimeError):
        prep.get_available_date_range()


def test_load_daily_csv_mixed_dates_tz_and_negative_price_sanitization(tmp_path):
    csv_path = tmp_path / "TEST_daily.csv"
    csv_path.write_text(
        "date,open,high,low,close,volume\n"
        "2024-01-03 00:00:00,101,105,99,104,1000\n"
        "2024-01-02T10:00:00-05:00,100,104,98,-5.0,2000\n"
        "2024-01-04,102,106,100,105,1500\n",
        encoding="utf-8",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = load_daily_csv("TEST", str(tmp_path), start_date="2024-01-02", end_date="2024-01-04")

    assert list(df.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    # Negative close sanitized to NaN, while open/high/low/volume on that row are preserved
    assert np.isnan(df.iloc[0]["close"])
    assert df.iloc[0]["open"] == 100.0
    assert df.iloc[0]["volume"] == 2000.0
