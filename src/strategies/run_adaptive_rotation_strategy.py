"""
Adaptive Rotation Strategy Runner
===================================

Command-line tool for running the Adaptive Multi-Asset Rotation Strategy

Usage:
    # Run for a single date
    python run_adaptive_rotation_strategy.py --config path/to/config.yaml --date 2024-02-01
    
    # Run backtest
    python run_adaptive_rotation_strategy.py --backtest --start 2023-01-01 --end 2024-12-31
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple
import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.strategies.adaptive_rotation import AdaptiveRotationEngine
from src.strategies.adaptive_rotation.data_preprocessor import DataPreprocessor


def _atomic_write_via_callback(target_path: Path, writer_fn) -> None:
    """Write a file atomically via a temporary sibling in the same directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target_path.parent), prefix=".tmp_", suffix=target_path.suffix)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer_fn(tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _timestamp_to_unit_int64(ts: pd.Timestamp, unit: str) -> Optional[int]:
    """Convert a Timestamp to UTC-normalized int64 ticks matching ``unit``."""
    if pd.isna(ts):
        return None
    t = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts
    return int(np.datetime64(t.to_datetime64(), unit).astype(np.int64))


def _index_to_utc_int64(idx: pd.Index) -> Optional[Tuple[np.ndarray, str]]:
    """Return (UTC-normalized int64 native-unit array, unit) for DatetimeIndex."""
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.asi8, idx.unit


def _extract_latest_daily_prices(
    preprocessor: DataPreprocessor,
    symbols: Iterable[str],
    as_of_date: pd.Timestamp,
    unit_val_cache: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Extract latest finite daily close <= as_of_date for ``symbols`` in one O(P log T) pass."""
    daily_data = getattr(preprocessor, "daily_data", None)
    if not isinstance(daily_data, dict):
        res: Dict[str, float] = {}
        for sym in symbols:
            s_map = preprocessor.get_daily_data_as_of(as_of_date, symbols=[sym])
            ser = s_map.get(sym)
            if ser is not None and len(ser) > 0:
                val = float(ser.iloc[-1])
                if np.isfinite(val):
                    res[sym] = val
        return res

    prices: Dict[str, float] = {}
    for sym in symbols:
        df = daily_data.get(sym)
        if df is None or len(df) == 0 or "close" not in df.columns:
            continue
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.to_datetime(idx)
        if idx.is_monotonic_increasing:
            unit = idx.unit
            cutoff = unit_val_cache.get(unit) if unit_val_cache is not None else None
            if cutoff is None:
                cutoff = _timestamp_to_unit_int64(as_of_date, unit)
                if cutoff is not None and unit_val_cache is not None:
                    unit_val_cache[unit] = cutoff
            if cutoff is not None:
                idx_i8 = idx.asi8 if idx.tz is None else idx.tz_convert("UTC").tz_localize(None).asi8
                hi = int(np.searchsorted(idx_i8, cutoff, side="right"))
            else:
                hi = int((idx <= as_of_date).sum())
            if hi <= 0:
                continue
            val = float(df["close"].iloc[hi - 1])
        else:
            sub = df.loc[idx <= as_of_date, "close"]
            if len(sub) == 0:
                continue
            val = float(sub.iloc[-1])
        if np.isfinite(val):
            prices[sym] = val
    return prices


def _extract_monitoring_series(
    preprocessor: DataPreprocessor,
    symbols: List[str],
    as_of_date: pd.Timestamp,
    unit_val_cache: Optional[Dict[str, int]] = None,
) -> Dict[str, pd.Series]:
    """Extract daily close slices <= as_of_date for monitoring symbols without DataFrame slicing."""
    daily_data = getattr(preprocessor, "daily_data", None)
    if not isinstance(daily_data, dict):
        return preprocessor.get_daily_data_as_of(as_of_date, symbols=symbols)

    out: Dict[str, pd.Series] = {}
    for sym in symbols:
        df = daily_data.get(sym)
        if df is None or len(df) == 0 or "close" not in df.columns:
            continue
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.to_datetime(idx)
        if idx.is_monotonic_increasing:
            unit = idx.unit
            cutoff = unit_val_cache.get(unit) if unit_val_cache is not None else None
            if cutoff is None:
                cutoff = _timestamp_to_unit_int64(as_of_date, unit)
                if cutoff is not None and unit_val_cache is not None:
                    unit_val_cache[unit] = cutoff
            if cutoff is not None:
                idx_i8 = idx.asi8 if idx.tz is None else idx.tz_convert("UTC").tz_localize(None).asi8
                hi = int(np.searchsorted(idx_i8, cutoff, side="right"))
            else:
                hi = int((idx <= as_of_date).sum())
            if hi > 0:
                out[sym] = df["close"].iloc[:hi]
        else:
            sub = df.loc[idx <= as_of_date, "close"]
            if len(sub) > 0:
                out[sym] = sub
    return out


def run_single_date(config_path: str, as_of_date: str, data_dir: str = None):
    """
    Run strategy for a single date
    
    Args:
        config_path: Path to configuration file
        as_of_date: Decision date (format: YYYY-MM-DD)
        data_dir: Optional data directory path
    """
    print(f"\n{'='*60}")
    print(f"Running Adaptive Rotation Strategy")
    print(f"Config: {config_path}")
    print(f"Date: {as_of_date}")
    print(f"{'='*60}\n")
    
    # 1. Load data first
    print("1. Loading and preprocessing data...")
    from src.strategies.adaptive_rotation.config_loader import load_config
    config = load_config(config_path)
    preprocessor = DataPreprocessor(config)
    preprocessor.load_and_prepare(data_dir=data_dir)
    
    # 2. Initialize engine with preprocessor
    print("2. Initializing strategy engine...")
    engine = AdaptiveRotationEngine(config=config_path, data_preprocessor=preprocessor)
    config = engine.get_config()
    
    # Get data as of the decision date
    raw_data = preprocessor.get_data_as_of(as_of_date)
    price_data = {symbol: df['close'] for symbol, df in raw_data.items()}

    print(f"   - Loaded {len(price_data)} assets")
    non_empty_starts = [s.index.min() for s in price_data.values() if len(s) > 0]
    if non_empty_starts:
        print(f"   - Data range: {min(non_empty_starts)} to {as_of_date}")

    # 3. Run strategy
    print(f"\n3. Running strategy to generate target weights...")
    weights, audit_log = engine.run(
        price_data=price_data,
        as_of_date=as_of_date
    )

    # 4. Display results
    print(f"\n{'='*60}")
    print("Strategy Output")
    print(f"{'='*60}")

    print(f"\nMarket Regime: {weights.regime_state}")
    print(f"Total Invested: {weights.get_invested_weight():.2%}")
    print(f"Cash Position: {weights.cash_weight:.2%}")

    print(f"\nTarget Portfolio ({len(weights.weights)} assets):")
    print("-" * 40)
    for symbol, weight in sorted(weights.weights.items(),
                                  key=lambda x: x[1], reverse=True):
        print(f"  {symbol:8s}: {weight:7.2%}")

    # 5. Save audit log atomically (using config path)
    output_dir = Path(config.paths.audit_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audit_file = output_dir / f"audit_{as_of_date}.json"
    _atomic_write_via_callback(audit_file, lambda p: audit_log.to_json(str(p)))
    print(f"\nAudit log saved to: {audit_file}")

    return weights, audit_log


def run_backtest(config_path: str, start_date: str, end_date: str, 
                 data_dir: str = None, freq: str = "W-FRI", 
                 daily_fast_track: bool = True):
    """
    Run backtest over a date range
    
    Args:
        config_path: Path to configuration file
        start_date: Backtest start date (format: YYYY-MM-DD)
        end_date: Backtest end date (format: YYYY-MM-DD)
        data_dir: Optional data directory path
        freq: Regular rebalance frequency (default: W-FRI)
        daily_fast_track: Enable daily Fast Risk-Off monitoring (default: True)
    """
    print(f"\n{'='*60}")
    print(f"Running Backtest")
    print(f"Config: {config_path}")
    print(f"Period: {start_date} to {end_date}")
    print(f"Rebalance: {freq}")
    print(f"Daily Fast Track: {'Enabled' if daily_fast_track else 'Disabled'}")
    print(f"{'='*60}\n")
    
    # 1. Load data first
    print("1. Loading and preprocessing data...")
    from src.strategies.adaptive_rotation.config_loader import load_config
    config = load_config(config_path)
    preprocessor = DataPreprocessor(config)
    preprocessor.load_and_prepare(data_dir=data_dir)
    
    # 2. Initialize engine with preprocessor
    print("2. Initializing strategy engine...")
    engine = AdaptiveRotationEngine(config=config_path, data_preprocessor=preprocessor)
    config = engine.get_config()
    
    # 3. Generate decision dates
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    if start_ts > end_ts:
        print(f"\nWarning: start_date ({start_date}) > end_date ({end_date}); nothing to run.")
        return []

    weekly_dates = pd.date_range(start_ts, end_ts, freq=freq)
    weekly_date_set = set(weekly_dates)

    if daily_fast_track:
        # Get trading days for daily monitoring with safe fallback if ^GSPC is absent
        daily_data = getattr(preprocessor, "daily_data", None) or {}
        anchor_key = next(
            (k for k in ("^GSPC", "^VIX", "QQQ") if k in daily_data and len(daily_data[k]) > 0),
            None,
        )
        if anchor_key is not None:
            anchor_idx = daily_data[anchor_key].index
            daily_dates = anchor_idx[(anchor_idx >= start_ts) & (anchor_idx <= end_ts)]
        else:
            daily_dates = weekly_dates
        print(f"\n3. Running backtest with Daily Monitoring:")
        print(f"   - Weekly rebalance points: {len(weekly_dates)}")
        print(f"   - Daily monitoring: {len(daily_dates)} days")
        print(f"   - Daily checks: Fast Risk-Off + Stop-Loss")
        decision_dates = daily_dates  # Monitor every day
    else:
        decision_dates = weekly_dates
        print(f"\n3. Running {len(decision_dates)} weekly decision points...")

    if len(decision_dates) == 0:
        return []

    # Hoist loop-invariant imports once
    from src.strategies.adaptive_rotation.market_regime import check_fast_risk_off_trigger
    from src.strategies.adaptive_rotation.risk_manager import PositionState

    results = []
    current_positions = {}
    fast_track_active_until = None

    # Statistics tracking (DDS: only Weekly is rebalance, others are adjustments)
    fast_track_adjustment_count = 0
    stop_loss_adjustment_count = 0
    unit_val_cache: Dict[str, int] = {}
    n_decision_dates = len(decision_dates)

    for i, date in enumerate(decision_dates, 1):
        try:
            is_weekly = date in weekly_date_set

            # === Determine Action Type (Priority: Weekly > Fast Track > Stop-Loss) ===
            decision_type = None
            trigger_reasons = []

            # Priority 1: Weekly Rebalance (overrides everything else)
            if is_weekly:
                decision_type = 'weekly'
                trigger_reasons.append('weekly_rebalance')

            # Priority 2: Fast Risk-Off (only if not weekly)
            elif daily_fast_track:
                daily_prices = _extract_monitoring_series(
                    preprocessor, ['^GSPC', '^VIX', 'QQQ'], date, unit_val_cache
                )
                should_trigger_fast, signals = check_fast_risk_off_trigger(
                    daily_prices.get('^GSPC'),
                    daily_prices.get('QQQ'),
                    daily_prices.get('^VIX'),
                    date,
                    config
                )

                if should_trigger_fast and (fast_track_active_until is None or date > fast_track_active_until):
                    decision_type = 'fast_track_trigger'
                    fast_track_active_until = date + pd.Timedelta(days=config.fast_risk_off.behavior.duration_days)
                    trigger_reasons.append(f"fast_risk_off(Price={signals['price_shock']},Vol={signals['volatility_shock']})")

                    print(f"   [FAST TRACK TRIGGERED] {date.strftime('%Y-%m-%d')}: "
                          f"Price={signals['price_shock']}, Vol={signals['volatility_shock']}")

            # Priority 3: Stop-Loss (only if not weekly and no fast track)
            current_prices: Dict[str, float] = {}
            if decision_type not in ('weekly', 'fast_track_trigger') and current_positions:
                # Extract latest daily close for all held positions in a single batched O(P log T) pass
                current_prices = _extract_latest_daily_prices(
                    preprocessor, current_positions.keys(), date, unit_val_cache
                )

                risk_result = engine.risk_manager.check_stops(
                    current_positions,
                    current_prices,
                    date
                )

                if len(risk_result.triggered_stops) > 0:
                    decision_type = 'stop_loss_trigger'
                    trigger_reasons.append(f"stop_loss({len(risk_result.triggered_stops)}_positions)")

                    stopped_symbols = [s.symbol for s in risk_result.triggered_stops]
                    print(f"   [STOP-LOSS TRIGGERED] {date.strftime('%Y-%m-%d')}: {', '.join(stopped_symbols)}")

                    current_positions = risk_result.updated_positions

            # === Execute Actions Based on Decision Type ===
            if decision_type == 'weekly':
                # Slice weekly price data ONLY on weekly rebalance dates (saves ~80% of daily copies)
                raw_weekly = preprocessor.get_data_as_of(date)
                price_data = {symbol: df['close'] for symbol, df in raw_weekly.items()}

                weights, audit_log = engine.run(
                    price_data=price_data,
                    as_of_date=date,
                    current_positions=current_positions,
                    mode='backtest'
                )

                # Update current positions based on new weights (matching original weekly entry price)
                current_positions = {}
                for symbol, weight in weights.weights.items():
                    if weight > 0 and symbol in price_data:
                        price_series = price_data[symbol]
                        if len(price_series) == 0:
                            continue
                        last_val = float(price_series.iloc[-1])
                        if np.isfinite(last_val) and last_val > 0.0:
                            current_positions[symbol] = PositionState(
                                symbol=symbol,
                                entry_date=date,
                                entry_price=last_val,
                                peak_price=last_val,
                                peak_date=date
                            )

                results.append({
                    'date': date,
                    'invested': weights.get_invested_weight(),
                    'cash': weights.cash_weight,
                    'regime': weights.regime_state,
                    'num_assets': len(weights.weights),
                    'weights': weights,
                    'audit': audit_log,
                    'decision_type': decision_type,
                    'trigger_reasons': trigger_reasons
                })

            elif decision_type == 'fast_track_trigger':
                fast_config = config.fast_risk_off
                target_invested = 1.0 - fast_config.behavior.cash_floor  # 0.5

                if current_positions:
                    ft_prices = _extract_latest_daily_prices(
                        preprocessor, current_positions.keys(), date, unit_val_cache
                    )
                    for symbol in list(current_positions.keys()):
                        current_price = ft_prices.get(symbol)
                        if current_price is not None:
                            current_positions[symbol].update_peak(current_price, date)

                print(f"   [FAST TRACK ADJUSTMENT] Would reduce exposure to {target_invested:.1%} (event logged)")
                fast_track_adjustment_count += 1

            elif decision_type == 'stop_loss_trigger':
                stopped_symbols = [s.symbol for s in risk_result.triggered_stops]
                cooldown_days = config.cooldown.after_stop_days
                print(f"   [STOP-LOSS ADJUSTMENT] Exited {len(stopped_symbols)} positions: "
                      f"{', '.join(stopped_symbols)}")
                print(f"      Cooldown activated: {cooldown_days} days (blocks re-entry)")
                stop_loss_adjustment_count += 1

            # === No Action Needed: Update Peak Tracking (reusing batched current_prices) ===
            elif decision_type is None and current_positions:
                for symbol in list(current_positions.keys()):
                    current_price = current_prices.get(symbol)
                    if current_price is not None:
                        current_positions[symbol].update_peak(current_price, date)

            # Progress indicator
            if i % 100 == 0 or (decision_type in ['fast_track_trigger', 'stop_loss_trigger']):
                print(f"   Progress: {i}/{n_decision_dates} days scanned, "
                      f"{len(results)} weekly rebalances, "
                      f"{fast_track_adjustment_count} fast track adj, "
                      f"{stop_loss_adjustment_count} stop-loss adj")

        except Exception as e:
            date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
            print(f"   Warning: {date_str} failed - {str(e)}")
            continue
    
    # 4. Summarize results
    print(f"\n{'='*60}")
    print("Backtest Summary")
    print(f"{'='*60}")
    
    # Count different event types
    weekly_count = sum(1 for r in results if r.get('decision_type') == 'weekly')
    
    if daily_fast_track:
        print(f"\nDecision Points (Daily Monitoring Enabled):")
        print(f"  Days monitored: {len(decision_dates)}")
        print(f"  Weekly rebalances: {weekly_count} (Full strategy execution)")
        print(f"\nDaily Risk Adjustments (No Rebalance):")
        print(f"  Fast Track adjustments: {fast_track_adjustment_count} (Reduce exposure)")
        print(f"  Stop-Loss exits: {stop_loss_adjustment_count} (Clear positions)")
    else:
        print(f"\nSuccessful runs: {len(results)} / {len(decision_dates)} decision points")
    
    if results:
        avg_invested = sum(r['invested'] for r in results) / len(results)
        avg_num_assets = sum(r['num_assets'] for r in results) / len(results)
        
        print(f"\nAverage invested: {avg_invested:.2%}")
        print(f"Average # of assets: {avg_num_assets:.1f}")
        
        # Regime distribution
        regime_counts = {}
        for r in results:
            regime = r['regime']
            regime_counts[regime] = regime_counts.get(regime, 0) + 1
        
        print(f"\nRegime Distribution:")
        for regime, count in sorted(regime_counts.items()):
            print(f"  {regime:15s}: {count:4d} ({count/len(results)*100:.1f}%)")
        
        # Note: Fast Track and Stop-Loss events are logged inline during execution
        # They are not recorded in results[] as they don't trigger full rebalances
        
        # 5. Save results
        # Save summary CSV (using config weights_dir)
        weights_dir = Path(config.paths.weights_dir)
        weights_dir.mkdir(parents=True, exist_ok=True)
        
        summary_df = pd.DataFrame([{
            'date': r['date'],
            'invested': r['invested'],
            'cash': r['cash'],
            'regime': r['regime'],
            'num_assets': r['num_assets']
        } for r in results])
        
        summary_file = weights_dir / f"backtest_{start_date}_to_{end_date}.csv"
        _atomic_write_via_callback(summary_file, lambda p: summary_df.to_csv(p, index=False))
        print(f"\nBacktest summary saved to: {summary_file}")

        # Save detailed portfolio weights (new feature)
        weights_detail_df = engine.export_weights_to_dataframe(results)
        weights_detail_file = weights_dir / f"ars_portfolio_weights_{start_date}_to_{end_date}.csv"
        _atomic_write_via_callback(weights_detail_file, lambda p: weights_detail_df.to_csv(p, index=False))
        print(f"Detailed portfolio weights saved to: {weights_detail_file}")

        # Save audit logs atomically (using config audit_dir)
        audit_dir = Path(config.paths.audit_dir)
        audit_dir.mkdir(parents=True, exist_ok=True)

        for r in results:
            audit_file = audit_dir / f"audit_{r['date'].strftime('%Y-%m-%d')}.json"
            _atomic_write_via_callback(audit_file, lambda p, a=r['audit']: a.to_json(str(p)))

        print(f"Audit logs saved to: {audit_dir}")

        # 6. Performance analysis & equity curve
        _generate_performance_report(
            weights_detail_df, start_date, end_date,
            data_dir or str(config.paths.data_root), weights_dir
        )

    return results


def _load_sorted_close_series(csv_path: Path) -> Optional[pd.Series]:
    """Load, chronologically sort, and deduplicate a symbol's daily close series from CSV."""
    df = pd.read_csv(csv_path, usecols=["date", "close"])
    dt = pd.to_datetime(df["date"], format="mixed", errors="coerce")
    close_vals = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    valid_dt = dt.notna().to_numpy()
    if not valid_dt.any():
        return None
    dt_idx = pd.DatetimeIndex(dt[valid_dt])
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
    ser = pd.Series(close_vals[valid_dt], index=dt_idx, name="close")
    if not ser.index.is_monotonic_increasing:
        ser = ser.sort_index()
    if not ser.index.is_unique:
        ser = ser[~ser.index.duplicated(keep="last")]
    return ser


def _align_series_to_dates(
    series: pd.Series,
    target_idx: pd.DatetimeIndex,
    target_i8: np.ndarray,
    target_unit: str,
) -> np.ndarray:
    """Vectorized O(T + W log T) as-of price alignment returning last finite close <= each target date."""
    vals = series.to_numpy(dtype=np.float64, copy=False)
    finite = np.isfinite(vals)
    if not finite.any():
        return np.full(len(target_idx), np.nan, dtype=np.float64)

    meta = _index_to_utc_int64(series.index)
    if meta is not None:
        src_i8, src_unit = meta
        if src_unit != target_unit:
            src_i8 = series.index.as_unit(target_unit).asi8
        src_i8 = src_i8[finite]
        src_vals = vals[finite]
        pos = np.searchsorted(src_i8, target_i8, side="right") - 1
        out = np.full(len(target_idx), np.nan, dtype=np.float64)
        valid_pos = pos >= 0
        out[valid_pos] = src_vals[pos[valid_pos]]
        return out

    # Fallback for non-DatetimeIndex
    return series.reindex(target_idx, method="ffill").to_numpy(dtype=np.float64, na_value=np.nan)


def _compute_portfolio_equity(
    weights_df: pd.DataFrame,
    prices: Dict[str, pd.Series],
) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """
    Compute portfolio equity curve starting at 1.0 using vectorized O(T + W log T + W * P)
    as-of price alignment and matrix period returns.
    """
    n_dates = len(weights_df)
    if n_dates == 0:
        return pd.DatetimeIndex([]), np.empty(0, dtype=np.float64)

    date_idx = pd.DatetimeIndex(pd.to_datetime(weights_df["date"], format="mixed"))
    if date_idx.tz is not None:
        date_idx = date_idx.tz_convert("UTC").tz_localize(None)

    if n_dates == 1 or not prices:
        return date_idx, np.ones(n_dates, dtype=np.float64)

    meta_cols = {"date", "cash", "regime"}
    asset_cols = [c for c in weights_df.columns if c not in meta_cols and c in prices]
    if not asset_cols:
        return date_idx, np.ones(n_dates, dtype=np.float64)

    target_unit = date_idx.unit
    target_i8 = date_idx.asi8

    w_mat = np.empty((n_dates - 1, len(asset_cols)), dtype=np.float64)
    p_mat = np.empty((n_dates, len(asset_cols)), dtype=np.float64)

    active_any = False
    for col_i, sym in enumerate(asset_cols):
        w_col = pd.to_numeric(weights_df[sym], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        w_col_pos = np.where(np.isfinite(w_col[:-1]) & (w_col[:-1] > 0.0), w_col[:-1], 0.0)
        if w_col_pos.any():
            active_any = True
            p_mat[:, col_i] = _align_series_to_dates(prices[sym], date_idx, target_i8, target_unit)
        else:
            p_mat[:, col_i] = np.nan
        w_mat[:, col_i] = w_col_pos

    if not active_any:
        return date_idx, np.ones(n_dates, dtype=np.float64)

    p0 = p_mat[:-1]
    p1 = p_mat[1:]
    valid = (w_mat > 0.0) & np.isfinite(p0) & np.isfinite(p1) & (p0 != 0.0)
    safe_p0 = np.where(valid, p0, 1.0)
    asset_rets = np.where(valid, w_mat * (p1 / safe_p0 - 1.0), 0.0)
    period_returns = asset_rets.sum(axis=1)

    portfolio_values = np.empty(n_dates, dtype=np.float64)
    portfolio_values[0] = 1.0
    np.cumprod(1.0 + period_returns, out=portfolio_values[1:])
    return date_idx, portfolio_values


def _compute_series_metrics(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    years: Optional[float] = None,
) -> Dict[str, object]:
    """Compute annualized return, volatility, Sharpe, max drawdown, Calmar, and win rate in one pass."""
    n = len(values)
    if n == 0:
        return {
            "total_ret": 0.0,
            "cum_multiple": 1.0,
            "ann_ret": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "win_rate": 0.0,
            "drawdown": np.empty(0, dtype=np.float64),
        }

    total_ret = float(values[-1] - 1.0)
    cum_multiple = float(values[-1])
    if years is None:
        years = (dates[-1] - dates[0]).days / 365.25 if n >= 2 else 0.0

    if years > 0.0 and np.isfinite(cum_multiple):
        if cum_multiple > 0.0:
            ann_ret = float(cum_multiple ** (1.0 / years) - 1.0)
        else:
            ann_ret = -1.0
    else:
        ann_ret = 0.0

    if n >= 2:
        prev = values[:-1]
        curr = values[1:]
        rets = np.full(n - 1, np.nan, dtype=np.float64)
        nz = prev != 0.0
        rets[nz] = (curr[nz] - prev[nz]) / prev[nz]
        finite_rets = rets[np.isfinite(rets)]
    else:
        finite_rets = np.empty(0, dtype=np.float64)

    if len(finite_rets) >= 2:
        ann_vol = float(np.std(finite_rets, ddof=1) * np.sqrt(52.0))
    else:
        ann_vol = 0.0

    sharpe = float(ann_ret / ann_vol) if ann_vol > 0.0 else 0.0

    cummax = np.maximum.accumulate(values)
    dd = np.full(n, np.nan, dtype=np.float64)
    pos_cm = cummax > 0.0
    dd[pos_cm] = (values[pos_cm] - cummax[pos_cm]) / cummax[pos_cm]
    finite_dd = dd[np.isfinite(dd)]
    max_dd = float(np.min(finite_dd)) if len(finite_dd) > 0 else 0.0

    calmar = float(ann_ret / abs(max_dd)) if max_dd != 0.0 else 0.0
    win_rate = float(np.count_nonzero(finite_rets > 0.0) / len(finite_rets)) if len(finite_rets) > 0 else 0.0

    return {
        "total_ret": total_ret,
        "cum_multiple": cum_multiple,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "drawdown": dd,
    }


def _generate_performance_report(weights_df, start_date, end_date, data_dir, output_dir):
    """Generate performance metrics and equity curve chart after backtest."""

    print(f"\n{'='*60}")
    print("Performance Analysis")
    print(f"{'='*60}")

    if weights_df is None or len(weights_df) == 0:
        print("\n(No backtest rows available — skipping performance analysis)")
        return {}

    meta_cols = {"date", "cash", "regime"}
    asset_cols = [c for c in weights_df.columns if c not in meta_cols]

    # Load daily prices once for active assets only
    data_path = Path(data_dir)
    prices: Dict[str, pd.Series] = {}
    for sym in asset_cols:
        csv_path = data_path / f"{sym}_daily.csv"
        if csv_path.exists():
            ser = _load_sorted_close_series(csv_path)
            if ser is not None and len(ser) > 0:
                prices[sym] = ser

    date_idx, portfolio_values = _compute_portfolio_equity(weights_df, prices)
    equity = pd.DataFrame({"portfolio": portfolio_values}, index=date_idx)

    years = (date_idx[-1] - date_idx[0]).days / 365.25 if len(date_idx) >= 2 else 0.0
    target_unit = date_idx.unit
    target_i8 = date_idx.asi8

    # Benchmarks (vectorized alignment, safe when benchmark starts after backtest start)
    bench_metrics: Dict[str, Dict[str, object]] = {}
    for bench in ("SPY", "QQQ"):
        csv_path = data_path / f"{bench}_daily.csv"
        if not csv_path.exists():
            continue
        ser = _load_sorted_close_series(csv_path)
        if ser is None or len(ser) == 0:
            continue
        vals = ser.to_numpy(dtype=np.float64, copy=False)
        finite = np.isfinite(vals) & (vals > 0.0)
        if not finite.any():
            continue
        clean_ser = pd.Series(vals[finite], index=ser.index[finite])
        src_i8, src_unit = _index_to_utc_int64(clean_ser.index)
        if src_unit != target_unit:
            src_i8 = clean_ser.index.as_unit(target_unit).asi8

        start_pos = int(np.searchsorted(src_i8, target_i8[0], side="right")) - 1
        if start_pos < 0:
            # Benchmark starts after backtest start: normalize from first available overlapping price
            start_pos = int(np.searchsorted(src_i8, target_i8[0], side="left"))
            if start_pos >= len(clean_ser):
                continue
        start_price = float(clean_ser.iloc[start_pos])
        if not np.isfinite(start_price) or start_price <= 0.0:
            continue

        aligned_b = _align_series_to_dates(clean_ser, date_idx, target_i8, target_unit)
        if np.isnan(aligned_b[0]):
            aligned_b[0] = start_price
        # Forward fill any interior missing dates if present
        if np.isnan(aligned_b).any():
            aligned_b = pd.Series(aligned_b, index=date_idx).ffill().bfill().to_numpy(dtype=np.float64)
        equity[bench] = aligned_b / start_price
        bench_metrics[bench] = _compute_series_metrics(equity[bench].to_numpy(dtype=np.float64), date_idx, years=years)

    strat_metrics = _compute_series_metrics(portfolio_values, date_idx, years=years)
    ann_ret = strat_metrics["ann_ret"]
    ann_vol = strat_metrics["ann_vol"]
    sharpe = strat_metrics["sharpe"]
    max_dd = strat_metrics["max_dd"]
    calmar = strat_metrics["calmar"]
    win_rate = strat_metrics["win_rate"]
    drawdown = strat_metrics["drawdown"]

    # Print results table
    header = f"{'Metric':<25s} {'Strategy':>12s}"
    divider = "-" * 40
    for bench in ("SPY", "QQQ"):
        if bench in bench_metrics:
            header += f" {bench:>10s}"
            divider += "-" * 11

    print(f"\n{header}")
    print(divider)

    def _bench_metric(bench: str, fmt_fn) -> str:
        if bench in bench_metrics:
            return f" {fmt_fn(bench_metrics[bench]):>10s}"
        return ""

    rows = [
        ("Cumulative Return", f"{strat_metrics['cum_multiple']:.2f}x", lambda m: f"{m['cum_multiple']:.2f}x"),
        ("Annualized Return", f"{ann_ret:.2%}", lambda m: f"{m['ann_ret']:.2%}"),
        ("Annualized Volatility", f"{ann_vol:.2%}", lambda m: f"{m['ann_vol']:.2%}"),
        ("Sharpe Ratio", f"{sharpe:.2f}", lambda m: f"{m['sharpe']:.2f}" if m["ann_vol"] > 0 else "N/A"),
        ("Max Drawdown", f"{max_dd:.2%}", lambda m: f"{m['max_dd']:.2%}"),
        ("Calmar Ratio", f"{calmar:.2f}", None),
        ("Win Rate", f"{win_rate:.2%}", None),
    ]

    for label, val, bench_fn in rows:
        line = f"{label:<25s} {val:>12s}"
        if bench_fn:
            for b in ("SPY", "QQQ"):
                line += _bench_metric(b, bench_fn)
        print(line)

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[3, 1], sharex=True)
        fig.suptitle(
            f'Adaptive Rotation Strategy \u2014 Backtest ({start_date} to {end_date})',
            fontsize=15, fontweight='bold'
        )

        ax1.plot(equity.index, equity['portfolio'],
                 label=f'Adaptive Rotation ({equity["portfolio"].iloc[-1]:.2f}x)',
                 color='#2563eb', linewidth=2)
        if 'SPY' in equity.columns:
            ax1.plot(equity.index, equity['SPY'],
                     label=f'SPY ({equity["SPY"].iloc[-1]:.2f}x)',
                     color='#6b7280', linewidth=1.2, alpha=0.8)
        if 'QQQ' in equity.columns:
            ax1.plot(equity.index, equity['QQQ'],
                     label=f'QQQ ({equity["QQQ"].iloc[-1]:.2f}x)',
                     color='#f59e0b', linewidth=1.2, alpha=0.8)
        ax1.set_ylabel('Growth of $1', fontsize=12)
        ax1.legend(fontsize=11, loc='upper left')
        ax1.grid(True, alpha=0.3)

        ax2.fill_between(equity.index, drawdown, 0, color='#ef4444', alpha=0.4)
        ax2.plot(equity.index, drawdown, color='#ef4444', linewidth=0.8)
        ax2.set_ylabel('Drawdown', fontsize=12)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        plt.xticks(rotation=45)

        stats_text = (
            f'Ann. Return: {ann_ret:.1%}  |  Sharpe: {sharpe:.2f}  |  '
            f'Max DD: {max_dd:.1%}  |  Calmar: {calmar:.2f}'
        )
        fig.text(0.5, 0.02, stats_text, ha='center', fontsize=11,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#f0f9ff', edgecolor='#bfdbfe'))

        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        chart_file = output_path / f"backtest_{start_date}_to_{end_date}.png"
        _atomic_write_via_callback(chart_file, lambda p: plt.savefig(p, dpi=150, bbox_inches='tight'))
        plt.close()
        print(f"\nEquity curve saved to: {chart_file}")
    except ImportError:
        print("\n(matplotlib not installed — skipping chart generation)")

    return {"strategy": strat_metrics, "benchmarks": bench_metrics, "equity": equity}


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Run Adaptive Multi-Asset Rotation Strategy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run for a single date
  python run_adaptive_rotation_strategy.py \\
      --config src/strategies/AdaptiveRotationConf_v1.2.1.yaml \\
      --date 2024-02-01

  # Run backtest
  python run_adaptive_rotation_strategy.py \\
      --config src/strategies/AdaptiveRotationConf_v1.2.1.yaml \\
      --backtest \\
      --start 2023-01-01 \\
      --end 2024-12-31
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='src/strategies/AdaptiveRotationConf_v1.2.1.yaml',
        help='Path to configuration file (default: src/strategies/AdaptiveRotationConf_v1.2.1.yaml)'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='Data directory path (default: use path from config file)'
    )
    
    # Single run mode
    parser.add_argument(
        '--date',
        type=str,
        help='Run for single date (format: YYYY-MM-DD)'
    )
    
    # Backtest mode
    parser.add_argument(
        '--backtest',
        action='store_true',
        help='Run in backtest mode'
    )
    
    parser.add_argument(
        '--start',
        type=str,
        help='Backtest start date (format: YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end',
        type=str,
        help='Backtest end date (format: YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--freq',
        type=str,
        default='W-FRI',
        help='Rebalance frequency (default: W-FRI for weekly on Friday)'
    )
    
    parser.add_argument(
        '--no-daily-fast-track',
        action='store_true',
        help='Disable daily Fast Risk-Off monitoring (default: enabled)'
    )
    
    args = parser.parse_args()
    
    try:
        if args.backtest:
            # Backtest mode
            if not args.start or not args.end:
                parser.error("Backtest mode requires --start and --end arguments")
            
            run_backtest(
                config_path=args.config,
                start_date=args.start,
                end_date=args.end,
                data_dir=args.data_dir,
                freq=args.freq,
                daily_fast_track=not args.no_daily_fast_track
            )
        
        elif args.date:
            # Single run mode
            run_single_date(
                config_path=args.config,
                as_of_date=args.date,
                data_dir=args.data_dir
            )
        
        else:
            parser.error("Please specify either --date or --backtest mode")
    
    except Exception as e:
        print(f"\nError: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()