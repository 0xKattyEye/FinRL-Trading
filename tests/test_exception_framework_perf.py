"""Exact parity, root-cause regression, and boundary tests for exception_framework."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.strategies.adaptive_rotation.exception_framework import (
    ExceptionDetector,
    check_all_candidates,
    check_asset_exception,
    check_mk_persistence,
    check_strong_signal_rule,
    count_triggers_in_window,
    find_exceptions_in_pool,
)


def _make_pool(seed: int = 77, n_assets: int = 40, n_weeks: int = 200):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-03", periods=n_weeks, freq="W-FRI")
    bench = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.015, n_weeks))), index=dates)

    zscores = {}
    prices = {}
    for i in range(n_assets):
        sym = f"A{i:03d}"
        z = rng.normal(0.3, 1.1, n_weeks)
        # Inject occasional persistence and strong-signal regimes
        if i % 10 == 0 and n_weeks >= 160:
            z[120:130] = rng.uniform(2.7, 3.2, 10)
            z[150:156] = rng.uniform(3.6, 4.5, 6)
        elif i % 10 == 5 and n_weeks >= 160:
            z[150:155] = rng.uniform(3.6, 4.8, 5)
        zscores[sym] = pd.Series(z, index=dates)
        drift = 0.012 if i % 10 == 5 else 0.002
        p = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.02, n_weeks)))
        prices[sym] = pd.Series(p, index=dates)
    return dates, bench, zscores, prices


def test_batch_detection_exact_parity_with_and_without_strong_signal():
    dates, bench, zscores, prices = _make_pool(n_assets=40, n_weeks=200)
    detector = ExceptionDetector(
        z_threshold=2.5,
        lookback_weeks=4,
        min_trigger_count=2,
        strong_signal_enabled=True,
        strong_signal_z_threshold=3.5,
        strong_signal_return_multiplier=1.5,
        strong_signal_return_lookback=12,
        strong_signal_require_positive=True,
    )

    for d_idx in (50, 125, 152, 180):
        as_of = dates[d_idx]
        res = detector.detect_exceptions(
            asset_zscores=zscores,
            as_of_date=as_of,
            asset_prices=prices,
            benchmark_prices=bench,
        )
        assert len(res.candidates) == 40

        # Verify every candidate against direct single-asset reference logic
        ref_qualified = []
        for sym, z_ser in zscores.items():
            z_win = z_ser[z_ser.index <= as_of].iloc[-4:]
            trig_cnt = int((z_win > 2.5).sum())
            latest_z = float(z_win.iloc[-1])
            strong_ok, strong_ar, strong_br, _ = check_strong_signal_rule(
                sym,
                latest_z,
                prices[sym][prices[sym].index <= as_of],
                bench[bench.index <= as_of],
                z_threshold=3.5,
                return_multiplier=1.5,
                return_lookback_weeks=12,
                require_positive_return=True,
            )
            cand = res.candidates[sym]
            assert cand.trigger_count == trig_cnt
            assert np.isclose(cand.latest_zscore, latest_z, rtol=0.0, atol=0.0, equal_nan=True)
            assert cand.strong_signal_qualified is strong_ok
            if strong_ar is not None:
                assert np.isclose(cand.strong_signal_return, strong_ar, rtol=0.0, atol=1e-15)
                assert np.isclose(cand.strong_signal_benchmark_return, strong_br, rtol=0.0, atol=1e-15)
            else:
                assert cand.strong_signal_return is None
                assert cand.strong_signal_benchmark_return is None
            if cand.qualifies:
                ref_qualified.append(sym)

        assert set(res.get_qualified_symbols()) == set(ref_qualified)
        # Finite latest_zscores must be monotonically non-increasing
        finite_zs = [c.latest_zscore for c in res.exceptions if np.isfinite(c.latest_zscore)]
        assert finite_zs == sorted(finite_zs, reverse=True)


def test_pool_deduplication_and_nan_sort_order_determinism():
    dates, bench, zscores, prices = _make_pool(seed=12, n_assets=10, n_weeks=40)

    # Inject a strong-signal asset whose latest_zscore is NaN (fails strong signal)
    # and an asset qualifying via M/K persistence whose latest_zscore is NaN
    z_nan_persist = pd.Series([3.0, 3.1, 3.2, np.nan], index=dates[:4])
    z_high = pd.Series([2.6, 2.7, 2.8, 3.9], index=dates[:4])
    z_mid = pd.Series([2.6, 2.7, 2.8, 3.1], index=dates[:4])
    z_low = pd.Series([2.6, 2.7, 2.8, 2.6], index=dates[:4])
    pool_z = {"NAN_P": z_nan_persist, "HIGH": z_high, "MID": z_mid, "LOW": z_low}

    # Duplicate candidate_pool entries must not produce duplicate ExceptionCandidates
    res = find_exceptions_in_pool(
        pool_z,
        z_threshold=2.5,
        lookback_weeks=4,
        min_trigger_count=2,
        as_of_date=dates[3],
        candidate_pool=["HIGH", "HIGH", "NAN_P", "MID", "LOW", "LOW"],
    )
    assert [c.symbol for c in res] == ["HIGH", "MID", "LOW", "NAN_P"]

    # Also check check_all_candidates deduplicates cleanly
    all_cands = check_all_candidates(
        pool_z,
        z_threshold=2.5,
        lookback_weeks=4,
        min_trigger_count=2,
        as_of_date=dates[3],
        candidate_pool=["HIGH", "HIGH", "MID"],
    )
    assert list(all_cands.keys()) == ["HIGH", "MID"]

    # Nullable Float64 with pd.NA must not raise TypeError
    z_nullable = pd.Series([3.0, 3.1, 3.2, pd.NA], index=dates[:4], dtype="Float64")
    cand_na = check_asset_exception("NULLZ", z_nullable, 2.5, 4, 2, as_of_date=dates[3])
    assert np.isnan(cand_na.latest_zscore)
    assert cand_na.trigger_count == 3
    assert cand_na.qualifies is True


def test_count_triggers_and_mk_persistence_boundary_conditions():
    dates = pd.date_range("2024-01-05", periods=6, freq="W-FRI")
    z = pd.Series([1.0, 2.6, 2.7, np.nan, 2.9, 1.5], index=dates)

    assert count_triggers_in_window(z, 2.5, 0) == (0, [])
    assert count_triggers_in_window(z, 2.5, -3) == (0, [])
    assert check_mk_persistence(z, 2.5, 0, 2) is False
    assert check_mk_persistence(z, 2.5, -2, 1) is False
    assert check_mk_persistence(z, 2.5, 0, 0) is True

    cnt, t_dates = count_triggers_in_window(z, 2.5, 5)
    assert cnt == 3
    assert t_dates == [dates[1], dates[2], dates[4]]
    assert check_mk_persistence(z, 2.5, 5, 3) is True
    assert check_mk_persistence(z, 2.5, 5, 4) is False


def test_strong_signal_misaligned_unsorted_duplicates_and_tz():
    bench_dates = pd.date_range("2024-01-05", periods=15, freq="W-FRI")
    bench_vals = [100.0] * 3 + list(np.linspace(100.0, 110.0, 12))
    bench = pd.Series(bench_vals, index=bench_dates)

    # Misaligned with missing date + duplicate date + unsorted
    asset_dates = bench_dates.delete([1]).append(pd.DatetimeIndex([bench_dates[-1]]))
    asset_vals = [100.0] + [118.0] * 13 + [118.0]
    asset = pd.Series(asset_vals, index=asset_dates).sample(frac=1.0, random_state=9)

    ok, ar, br, _ = check_strong_signal_rule(
        "AAPL",
        latest_zscore=4.0,
        asset_prices=asset,
        benchmark_prices=bench,
        return_multiplier=1.5,
        return_lookback_weeks=12,
        require_positive_return=True,
    )
    assert ok is False
    assert np.isclose(ar, 0.0, atol=1e-15)
    assert np.isclose(br, (110.0 - bench_vals[3]) / bench_vals[3], atol=1e-15)

    # Cross-tz aware UTC vs naive works cleanly
    ok_tz, _, _, _ = check_strong_signal_rule(
        "AAPL",
        latest_zscore=4.0,
        asset_prices=pd.Series(np.linspace(100.0, 130.0, 12), index=bench_dates[-12:].tz_localize("UTC")),
        benchmark_prices=pd.Series(np.linspace(100.0, 110.0, 12), index=bench_dates[-12:]),
    )
    assert ok_tz is True

    # Non-DatetimeIndex string dates in zscores do not crash strftime
    z_str = pd.Series([2.6, 2.7, 2.8, 2.9], index=["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26"])
    cand_str = check_asset_exception("STR", z_str, 2.5, 4, 2)
    assert cand_str.qualifies is True
    assert cand_str.trigger_dates == ["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26"]

    # from_config handles missing exception block safely
    det = ExceptionDetector.from_config(SimpleNamespace())
    assert det.z_threshold == 2.5
    assert det.lookback_weeks == 4
    assert det.min_trigger_count == 2
    assert det.strong_signal_enabled is False
