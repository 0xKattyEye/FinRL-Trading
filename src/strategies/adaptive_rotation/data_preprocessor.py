"""
Data Preprocessor for Adaptive Multi-Asset Rotation Strategy
=============================================================

This module handles loading, cleaning, and preprocessing of financial data:
- Load daily OHLCV data from CSV files
- Aggregate daily → weekly data
- Align all symbols to common trading calendar
- Point-in-time data slicing for walk-forward analysis

Key Principle: STRICT point-in-time integrity - no lookahead bias allowed!

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta
import warnings

from .utils.calendar_utils import (
    get_trading_calendar,
    get_week_end_dates,
    is_trading_day,
    align_to_trading_day,
)
from .config_loader import AdaptiveRotationConfig

logger = logging.getLogger(__name__)

_REQUIRED_DAILY_COLS = ["date", "open", "high", "low", "close", "volume"]
_WEEKLY_OHLCV_COLS = ["open", "high", "low", "close", "volume"]
_PRICE_COLS = ["open", "high", "low", "close"]
_DAY_NS = 86_400_000_000_000


def _index_to_utc_int64(idx: pd.DatetimeIndex) -> Tuple[np.ndarray, str]:
    """Return (int64 array in idx's native unit, unit str), normalizing tz to UTC naive only if needed."""
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.asi8, idx.unit


def _timestamp_to_utc_int64(ts: Union[str, pd.Timestamp], unit: str = "ns") -> int:
    """Convert a date-like scalar to UTC-normalized int64 in ``unit``."""
    t = pd.Timestamp(ts)
    if pd.isna(t):
        raise ValueError(f"Invalid timestamp: {ts!r}")
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return int(np.datetime64(t.to_datetime64(), unit).astype(np.int64))


def _searchsorted_index(idx: pd.DatetimeIndex, ts: Union[str, pd.Timestamp], side: str) -> int:
    """O(log T) binary search on DatetimeIndex without allocating a unit-converted index copy."""
    unit = idx.unit
    if isinstance(ts, pd.Timestamp) and ts.tzinfo is None and idx.tz is None:
        val = int(np.datetime64(ts.to_datetime64(), unit).astype(np.int64))
        return int(np.searchsorted(idx.asi8, val, side=side))
    if isinstance(ts, pd.Timestamp) and ts.tzinfo is not None and idx.tz is not None:
        ts_u = ts.tz_convert(idx.tz)
        val = int(np.datetime64(ts_u.to_datetime64(), unit).astype(np.int64))
        return int(np.searchsorted(idx.asi8, val, side=side))
    arr, unit = _index_to_utc_int64(idx)
    return int(np.searchsorted(arr, _timestamp_to_utc_int64(ts, unit=unit), side=side))


# ============================================================================
# Data Loading Functions
# ============================================================================

def load_daily_csv(
    symbol: str,
    data_dir: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load daily OHLCV data for a single symbol from CSV
    
    Args:
        symbol: Ticker symbol (e.g., "AAPL", "^GSPC")
        data_dir: Directory containing CSV files
        start_date: Optional start date (YYYY-MM-DD)
        end_date: Optional end date (YYYY-MM-DD)
    
    Returns:
        DataFrame with columns [date, open, high, low, close, volume]
        Index is DatetimeIndex
    
    Raises:
        FileNotFoundError: If CSV file not found
        ValueError: If data loading fails
    
    Examples:
        >>> df = load_daily_csv("AAPL", "./data/fmp_daily")
        >>> df = load_daily_csv("AAPL", "./data", "2020-01-01", "2023-12-31")
    """
    # Construct file path
    csv_path = Path(data_dir) / f"{symbol}_daily.csv"
    
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    
    try:
        # Load CSV
        df = pd.read_csv(csv_path)

        # Validate columns
        if not all(col in df.columns for col in _REQUIRED_DAILY_COLS):
            raise ValueError(f"Missing required columns in {symbol} data")

        # Parse dates safely across mixed string/tz formats and sort chronologically
        parsed_dates = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError(f"Invalid date values in {symbol} data")
        dt_idx = pd.DatetimeIndex(parsed_dates)
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
        df = df.drop(columns=["date"])
        df.index = dt_idx
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        # Filter date range via O(log T) binary search on native int64 timestamps
        if start_date is not None or end_date is not None:
            lo = 0 if start_date is None else _searchsorted_index(df.index, start_date, side="left")
            hi = len(df) if end_date is None else _searchsorted_index(df.index, end_date, side="right")
            df = df.iloc[lo:hi].copy()

        # Validate data
        if df.empty:
            raise ValueError(f"No data for {symbol} in specified date range")

        # Check for negative prices (only sanitize offending OHLC entries, preserving volume/extra cols)
        price_arr = df[_PRICE_COLS].to_numpy(dtype=np.float64, copy=True)
        neg_mask = price_arr < 0.0
        if neg_mask.any():
            logger.warning("Negative prices detected in %s, setting to NaN", symbol)
            price_arr[neg_mask] = np.nan
            for col_i, col_name in enumerate(_PRICE_COLS):
                df[col_name] = price_arr[:, col_i]

        return df

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to load {symbol}: {e}")


def load_multiple_symbols(
    symbols: List[str],
    data_dir: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    required: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Load daily data for multiple symbols
    
    Args:
        symbols: List of ticker symbols
        data_dir: Directory containing CSV files
        start_date: Optional start date (YYYY-MM-DD)
        end_date: Optional end date (YYYY-MM-DD)
        required: If True, raise error if any symbol fails to load
    
    Returns:
        Dict mapping symbol → DataFrame
    
    Raises:
        ValueError: If required=True and any symbol fails to load
    
    Examples:
        >>> data = load_multiple_symbols(["AAPL", "MSFT"], "./data")
        >>> aapl_df = data["AAPL"]
    """
    data = {}
    failed = []
    
    for symbol in symbols:
        try:
            df = load_daily_csv(symbol, data_dir, start_date, end_date)
            data[symbol] = df
        except Exception as e:
            if required:
                failed.append((symbol, str(e)))
            else:
                warnings.warn(f"Skipping {symbol}: {e}")
    
    if required and failed:
        error_msg = "\n".join([f"  - {sym}: {err}" for sym, err in failed])
        raise ValueError(f"Failed to load required symbols:\n{error_msg}")
    
    return data


# ============================================================================
# Weekly Aggregation Functions
# ============================================================================

def aggregate_daily_to_weekly(
    daily_df: pd.DataFrame,
    week_end_dates: pd.DatetimeIndex,
    method: str = "last_available",
) -> pd.DataFrame:
    """
    Aggregate daily OHLCV data to weekly frequency
    
    Aggregation rules:
    - Open: First day's open
    - High: Max high across week
    - Low: Min low across week
    - Close: Last day's close
    - Volume: Sum of daily volumes
    
    Args:
        daily_df: Daily OHLCV data with DatetimeIndex
        week_end_dates: Target week-end dates (usually Fridays)
        method: Aggregation method
            - "last_available": Use last available data before week end
            - "strict": Only use data exactly on week end dates
    
    Returns:
        Weekly OHLCV DataFrame indexed by week_end_dates
    
    Note:
        Uses point-in-time semantics - only data BEFORE week end is used
    
    Examples:
        >>> week_ends = get_week_end_dates("2020-01-01", "2020-12-31")
        >>> weekly = aggregate_daily_to_weekly(daily_df, week_ends)
    """
    if method not in ["last_available", "strict"]:
        raise ValueError(f"Invalid method: {method}")

    n_weeks = len(week_end_dates)
    if n_weeks == 0:
        return pd.DataFrame(
            {col: pd.Series(dtype=np.float64) for col in _WEEKLY_OHLCV_COLS},
            index=week_end_dates,
        )

    open_out = np.full(n_weeks, np.nan, dtype=np.float64)
    high_out = np.full(n_weeks, np.nan, dtype=np.float64)
    low_out = np.full(n_weeks, np.nan, dtype=np.float64)
    close_out = np.full(n_weeks, np.nan, dtype=np.float64)
    vol_out = np.full(n_weeks, np.nan, dtype=np.float64)

    n_days = len(daily_df)
    if n_days > 0:
        if not isinstance(daily_df.index, pd.DatetimeIndex):
            daily_df = daily_df.copy()
            daily_df.index = pd.to_datetime(daily_df.index)
        if not daily_df.index.is_monotonic_increasing:
            daily_df = daily_df.sort_index()

        is_sorted_weeks = isinstance(week_end_dates, pd.DatetimeIndex) and week_end_dates.is_monotonic_increasing
        w_idx = week_end_dates if is_sorted_weeks else pd.DatetimeIndex(week_end_dates).sort_values()

        day_arr, day_unit = _index_to_utc_int64(daily_df.index)
        if w_idx.tz is None and w_idx.unit == day_unit:
            week_arr = w_idx.asi8
        else:
            week_arr, _ = _index_to_utc_int64(w_idx)
            if w_idx.unit != day_unit:
                week_arr = w_idx.as_unit(day_unit).asi8

        open_arr = daily_df["open"].to_numpy(dtype=np.float64, copy=False)
        high_arr = daily_df["high"].to_numpy(dtype=np.float64, copy=False)
        low_arr = daily_df["low"].to_numpy(dtype=np.float64, copy=False)
        close_arr = daily_df["close"].to_numpy(dtype=np.float64, copy=False)
        vol_arr = daily_df["volume"].to_numpy(dtype=np.float64, copy=False)

        if method == "last_available":
            # ISO Monday 00:00 of each week_end, clamped to prev_week_end + 1 day
            norm_idx = w_idx.tz_convert("UTC").tz_localize(None) if w_idx.tz is not None else w_idx
            unit_per_day = 86_400 * (10 ** (9 if day_unit == "ns" else 6 if day_unit == "us" else 3 if day_unit == "ms" else 0))
            monday_raw = norm_idx.normalize().as_unit(day_unit).asi8 - (
                norm_idx.day_of_week.to_numpy(dtype=np.int64) * unit_per_day
            )
            start_raw = monday_raw.copy()
            if n_weeks > 1:
                np.maximum(start_raw[1:], week_arr[:-1] + unit_per_day, out=start_raw[1:])

            left = np.searchsorted(day_arr, start_raw, side="left")
            right = np.searchsorted(day_arr, week_arr, side="right")
            non_empty = left < right

            if non_empty.any():
                l_ne = left[non_empty]
                r_ne = right[non_empty]
                last_end = int(r_ne[-1])

                open_out[non_empty] = open_arr[l_ne]
                close_out[non_empty] = close_arr[r_ne - 1]

                if len(l_ne) == 1:
                    s0, e0 = int(l_ne[0]), int(r_ne[0])
                    high_out[non_empty] = np.fmax.reduce(high_arr[s0:e0])
                    low_out[non_empty] = np.fmin.reduce(low_arr[s0:e0])
                    vol_out[non_empty] = float(np.nansum(vol_arr[s0:e0]))
                else:
                    # Zero-copy view truncated at last_end so reduceat's final slice is exact
                    h_view = high_arr[:last_end]
                    l_view = low_arr[:last_end]
                    v_view = vol_arr[:last_end]

                    if np.array_equal(l_ne[1:], r_ne[:-1]):
                        high_out[non_empty] = np.fmax.reduceat(h_view, l_ne)
                        low_out[non_empty] = np.fmin.reduceat(l_view, l_ne)
                        vol_out[non_empty] = np.add.reduceat(
                            np.where(np.isnan(v_view), 0.0, v_view), l_ne
                        )
                    else:
                        # Difference-array mask for skipped daily bars between weeks (e.g., excluded Sundays)
                        diff = np.zeros(last_end + 1, dtype=np.int32)
                        g_starts = r_ne[:-1]
                        g_ends = l_ne[1:]
                        has_gap = g_starts < g_ends
                        np.add.at(diff, g_starts[has_gap], 1)
                        np.add.at(diff, g_ends[has_gap], -1)
                        gap_mask = np.cumsum(diff[:-1]) > 0

                        h_clean = np.where(gap_mask, -np.inf, h_view)
                        h_res = np.fmax.reduceat(h_clean, l_ne)
                        if np.isneginf(h_res).any():
                            h_exact = np.fmax.reduceat(np.where(gap_mask, np.nan, h_view), l_ne)
                            inf_sel = np.isneginf(h_res)
                            h_res = np.where(inf_sel, h_exact, h_res)
                        high_out[non_empty] = h_res

                        l_clean = np.where(gap_mask, np.inf, l_view)
                        l_res = np.fmin.reduceat(l_clean, l_ne)
                        if np.isposinf(l_res).any():
                            l_exact = np.fmin.reduceat(np.where(gap_mask, np.nan, l_view), l_ne)
                            inf_sel = np.isposinf(l_res)
                            l_res = np.where(inf_sel, l_exact, l_res)
                        low_out[non_empty] = l_res

                        v_clean = np.where(gap_mask | np.isnan(v_view), 0.0, v_view)
                        vol_out[non_empty] = np.add.reduceat(v_clean, l_ne)

        else:  # method == "strict"
            left = np.searchsorted(day_arr, week_arr, side="left")
            right = np.searchsorted(day_arr, week_arr, side="right")
            matched = left < right
            if matched.any():
                pos = right[matched] - 1  # keep last if duplicate timestamps exist
                open_out[matched] = open_arr[pos]
                high_out[matched] = high_arr[pos]
                low_out[matched] = low_arr[pos]
                close_out[matched] = close_arr[pos]
                vol_out[matched] = vol_arr[pos]

        if not is_sorted_weeks:
            order = np.argsort(pd.DatetimeIndex(week_end_dates).asi8, kind="mergesort")
            inv_order = np.empty_like(order)
            inv_order[order] = np.arange(n_weeks)
            open_out = open_out[inv_order]
            high_out = high_out[inv_order]
            low_out = low_out[inv_order]
            close_out = close_out[inv_order]
            vol_out = vol_out[inv_order]

    return pd.DataFrame(
        {
            "open": open_out,
            "high": high_out,
            "low": low_out,
            "close": close_out,
            "volume": vol_out,
        },
        index=week_end_dates,
    )


def aggregate_multiple_symbols_to_weekly(
    daily_data: Dict[str, pd.DataFrame],
    week_end_dates: pd.DatetimeIndex,
    method: str = "last_available",
) -> Dict[str, pd.DataFrame]:
    """
    Aggregate multiple symbols' daily data to weekly
    
    Args:
        daily_data: Dict mapping symbol → daily DataFrame
        week_end_dates: Target week-end dates
        method: Aggregation method ("last_available" or "strict")
    
    Returns:
        Dict mapping symbol → weekly DataFrame
    
    Examples:
        >>> weekly_data = aggregate_multiple_symbols_to_weekly(
        ...     daily_data, week_ends
        ... )
    """
    weekly_data = {}
    
    for symbol, daily_df in daily_data.items():
        try:
            weekly_df = aggregate_daily_to_weekly(daily_df, week_end_dates, method)
            weekly_data[symbol] = weekly_df
        except Exception as e:
            warnings.warn(f"Failed to aggregate {symbol}: {e}")
    
    return weekly_data


# ============================================================================
# Data Alignment Functions
# ============================================================================

def align_symbols_to_common_dates(
    data: Dict[str, pd.DataFrame],
    fill_method: str = "forward",
    max_fill_gaps: int = 2,
) -> Tuple[Dict[str, pd.DataFrame], pd.DatetimeIndex]:
    """
    Align all symbols to common date index
    
    This ensures all symbols have data for the same dates, which is required
    for correlation calculations, portfolio construction, etc.
    
    Args:
        data: Dict mapping symbol → DataFrame (with DatetimeIndex)
        fill_method: How to handle missing data
            - "forward": Forward fill (use last available)
            - "drop": Drop dates with any missing data
            - "none": Keep NaN values
        max_fill_gaps: Maximum consecutive gaps to forward fill (0 = no limit)
    
    Returns:
        (aligned_data, common_dates)
        - aligned_data: Dict mapping symbol → aligned DataFrame
        - common_dates: DatetimeIndex of common dates
    
    Raises:
        ValueError: If no common dates found
    
    Examples:
        >>> aligned, dates = align_symbols_to_common_dates(weekly_data)
    """
    if not data:
        raise ValueError("No data provided")
    if fill_method not in ("forward", "drop", "none"):
        raise ValueError(f"Invalid fill_method: {fill_method}")

    # Single-pass union of all date indices in native resolution (no unit-conversion copies)
    dfs = list(data.values())
    if all(isinstance(df.index, pd.DatetimeIndex) for df in dfs):
        first_idx = dfs[0].index
        first_tz = first_idx.tz
        first_unit = first_idx.unit
        if all(df.index.tz == first_tz and df.index.unit == first_unit for df in dfs[1:]):
            if len(dfs) == 1:
                all_dates = first_idx.unique().sort_values()
            else:
                union_vals = np.unique(np.concatenate([df.index.asi8 for df in dfs]))
                all_dates = pd.DatetimeIndex(
                    union_vals.view(f"datetime64[{first_unit}]"), tz=first_tz
                )
        elif all(df.index.tz == first_tz for df in dfs[1:]):
            union_ns = np.unique(
                np.concatenate([df.index.as_unit("ns").asi8 for df in dfs])
            )
            all_dates = pd.DatetimeIndex(
                union_ns.view("datetime64[ns]"), tz=first_tz
            ).as_unit(first_unit)
        else:
            all_dates = pd.DatetimeIndex([])
            for df in dfs:
                all_dates = all_dates.union(df.index)
            all_dates = all_dates.sort_values()
    else:
        all_dates = pd.DatetimeIndex([])
        for df in dfs:
            all_dates = all_dates.union(df.index)
        all_dates = all_dates.sort_values()

    if all_dates.empty:
        raise ValueError("No common dates found")

    if fill_method == "drop":
        n_dates = len(all_dates)
        all_vals = all_dates.asi8 if isinstance(all_dates, pd.DatetimeIndex) else None
        valid_mask = np.ones(n_dates, dtype=bool)
        for df in dfs:
            if not valid_mask.any():
                raise ValueError("No common dates found")
            if not df.index.is_unique:
                row_valid = df.reindex(all_dates).notna().all(axis=1).to_numpy()
                valid_mask &= row_valid
                continue
            row_valid = df.notna().all(axis=1).to_numpy(dtype=bool)
            if row_valid.all() and len(df) == n_dates and df.index.equals(all_dates):
                continue
            if (
                all_vals is not None
                and isinstance(df.index, pd.DatetimeIndex)
                and df.index.tz == all_dates.tz
                and df.index.unit == all_dates.unit
            ):
                sym_mask = np.zeros(n_dates, dtype=bool)
                if row_valid.any():
                    df_vals = df.index.asi8[row_valid]
                    pos = np.searchsorted(all_vals, df_vals)
                    in_bounds = (pos >= 0) & (pos < n_dates)
                    pos = pos[in_bounds]
                    pos = pos[all_vals[pos] == df_vals[in_bounds]]
                    sym_mask[pos] = True
                valid_mask &= sym_mask
            else:
                valid_mask &= df.reindex(all_dates).notna().all(axis=1).to_numpy()

        if not valid_mask.any():
            raise ValueError("No common dates found")

        common_dates = all_dates[valid_mask]
        aligned_data = {
            symbol: df.reindex(common_dates)
            for symbol, df in data.items()
        }
        return aligned_data, common_dates

    # fill_method in ("forward", "none"): single reindex per symbol
    aligned_data = {}
    for symbol, df in data.items():
        aligned_df = df.reindex(all_dates)
        if fill_method == "forward":
            aligned_df = aligned_df.ffill(limit=max_fill_gaps) if max_fill_gaps > 0 else aligned_df.ffill()
        aligned_data[symbol] = aligned_df

    return aligned_data, all_dates


# ============================================================================
# Point-in-Time Data Slicing (Critical for Walk-Forward)
# ============================================================================

def get_data_as_of_date(
    data: Dict[str, pd.DataFrame],
    as_of_date: Union[str, pd.Timestamp],
    lookback_periods: Optional[int] = None,
    include_as_of_date: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Get data strictly as of a specific date (point-in-time slice)
    
    This is CRITICAL for walk-forward analysis to prevent lookahead bias.
    
    Args:
        data: Dict mapping symbol → DataFrame with DatetimeIndex
        as_of_date: Cut-off date (YYYY-MM-DD or Timestamp)
        lookback_periods: Optional number of periods to include
            - If None, include all data up to as_of_date
            - If int, include last N periods up to as_of_date
        include_as_of_date: If True, include as_of_date in result
    
    Returns:
        Dict mapping symbol → sliced DataFrame
    
    Examples:
        >>> # Get all data up to 2024-02-01 (inclusive)
        >>> data_slice = get_data_as_of_date(data, "2024-02-01")
        
        >>> # Get last 26 weeks of data up to 2024-02-01
        >>> data_slice = get_data_as_of_date(data, "2024-02-01", lookback_periods=26)
    """
    side = "right" if include_as_of_date else "left"

    sliced_data = {}
    for symbol, df in data.items():
        n = len(df)
        if n == 0 or (lookback_periods is not None and lookback_periods <= 0):
            sliced_data[symbol] = df.iloc[0:0].copy()
            continue

        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.to_datetime(idx)
            df = df.set_axis(idx)

        if not idx.is_monotonic_increasing:
            df = df.sort_index()
            idx = df.index

        hi = _searchsorted_index(idx, as_of_date, side=side)
        if hi == 0:
            sliced_data[symbol] = df.iloc[0:0].copy()
        elif lookback_periods is None or lookback_periods >= hi:
            sliced_data[symbol] = df.iloc[0:hi].copy()
        else:
            sliced_data[symbol] = df.iloc[hi - lookback_periods : hi].copy()

    return sliced_data


def validate_sufficient_history(
    data: Dict[str, pd.DataFrame],
    min_periods: int,
    as_of_date: Union[str, pd.Timestamp],
) -> Tuple[bool, List[str]]:
    """
    Validate that all symbols have sufficient history as of date
    
    Args:
        data: Dict mapping symbol → DataFrame
        min_periods: Minimum required periods
        as_of_date: Date to check as of
    
    Returns:
        (is_valid, insufficient_symbols)
        - is_valid: True if all symbols have sufficient history
        - insufficient_symbols: List of symbols with insufficient data
    
    Examples:
        >>> is_valid, missing = validate_sufficient_history(
        ...     data, min_periods=26, as_of_date="2024-02-01"
        ... )
        >>> if not is_valid:
        ...     print(f"Insufficient data for: {missing}")
    """
    insufficient = []

    for symbol, df in data.items():
        if len(df) < min_periods:
            insufficient.append(symbol)
            continue

        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.to_datetime(idx)
        if idx.is_monotonic_increasing:
            available_periods = _searchsorted_index(idx, as_of_date, side="right")
        else:
            arr, unit = _index_to_utc_int64(idx)
            available_periods = int((arr <= _timestamp_to_utc_int64(as_of_date, unit=unit)).sum())

        if available_periods < min_periods:
            insufficient.append(symbol)

    is_valid = len(insufficient) == 0

    return is_valid, insufficient


# ============================================================================
# High-Level Data Loader
# ============================================================================

class DataPreprocessor:
    """
    High-level data preprocessing pipeline
    
    Handles complete workflow:
    1. Load daily CSVs for all required symbols
    2. Aggregate to weekly frequency
    3. Align all symbols to common calendar
    4. Provide point-in-time slicing for walk-forward
    
    Examples:
        >>> config = load_config("config.yaml")
        >>> preprocessor = DataPreprocessor(config)
        >>> 
        >>> # Load and prepare all data
        >>> preprocessor.load_and_prepare()
        >>> 
        >>> # Get data as of specific date
        >>> data_slice = preprocessor.get_data_as_of("2024-02-01")
        >>> 
        >>> # Check if sufficient history
        >>> is_valid = preprocessor.has_sufficient_history("2024-02-01", min_weeks=26)
    """
    
    def __init__(self, config: AdaptiveRotationConfig):
        """
        Initialize preprocessor with configuration
        
        Args:
            config: Strategy configuration
        """
        self.config = config
        self.daily_data: Optional[Dict[str, pd.DataFrame]] = None
        self.weekly_data: Optional[Dict[str, pd.DataFrame]] = None
        self.week_end_dates: Optional[pd.DatetimeIndex] = None
        self.common_dates: Optional[pd.DatetimeIndex] = None
    
    def load_and_prepare(
        self,
        data_dir: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ):
        """
        Load and prepare all data
        
        Args:
            data_dir: Data directory (defaults to config.paths.data_root)
            start_date: Start date (defaults to config.dates.start_date)
            end_date: End date (defaults to config.dates.end_date)
        
        Raises:
            ValueError: If data loading or processing fails
        """
        # Use config defaults if not specified
        if data_dir is None:
            data_dir = self.config.paths.data_root
            # Convert to absolute path if relative
            if not Path(data_dir).is_absolute():
                # Assume relative to project root (3 levels up from this file)
                module_dir = Path(__file__).parent
                project_root = module_dir.parent.parent.parent
                data_dir = str((project_root / data_dir).resolve())
        
        start_date = start_date or self.config.dates.start_date
        end_date = end_date or self.config.dates.end_date
        
        # Get required symbols
        symbols = self.config.get_required_symbols()
        
        print(f"[DataPreprocessor] Loading {len(symbols)} symbols from {data_dir}")
        
        # Load daily data
        self.daily_data = load_multiple_symbols(
            symbols=symbols,
            data_dir=data_dir,
            start_date=start_date,
            end_date=end_date,
            required=True,
        )
        
        print(f"[DataPreprocessor] Loaded daily data for {len(self.daily_data)} symbols")
        
        # Determine week-end dates
        # Use earliest start and latest end across all symbols
        all_start_dates = [df.index.min() for df in self.daily_data.values()]
        all_end_dates = [df.index.max() for df in self.daily_data.values()]
        
        data_start = min(all_start_dates)
        data_end = max(all_end_dates)
        
        self.week_end_dates = get_week_end_dates(
            start=data_start.strftime("%Y-%m-%d"),
            end=data_end.strftime("%Y-%m-%d"),
        )
        
        print(f"[DataPreprocessor] Week-end dates: {len(self.week_end_dates)} weeks")
        
        # Aggregate to weekly
        self.weekly_data = aggregate_multiple_symbols_to_weekly(
            daily_data=self.daily_data,
            week_end_dates=self.week_end_dates,
            method="last_available",
        )
        
        print(f"[DataPreprocessor] Aggregated to weekly for {len(self.weekly_data)} symbols")
        
        # Align symbols
        self.weekly_data, self.common_dates = align_symbols_to_common_dates(
            data=self.weekly_data,
            fill_method="forward",
            max_fill_gaps=2,
        )
        
        print(f"[DataPreprocessor] Aligned to {len(self.common_dates)} common dates")
        print(f"[DataPreprocessor] Date range: {self.common_dates[0]} to {self.common_dates[-1]}")
    
    def get_data_as_of(
        self,
        as_of_date: Union[str, pd.Timestamp],
        lookback_periods: Optional[int] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Get point-in-time data slice (WEEKLY data)
        
        Args:
            as_of_date: Cut-off date
            lookback_periods: Optional lookback window
        
        Returns:
            Dict mapping symbol → sliced DataFrame
        
        Raises:
            RuntimeError: If data not loaded yet
        """
        if self.weekly_data is None:
            raise RuntimeError("Data not loaded. Call load_and_prepare() first.")
        
        return get_data_as_of_date(
            data=self.weekly_data,
            as_of_date=as_of_date,
            lookback_periods=lookback_periods,
            include_as_of_date=True,
        )
    
    def get_daily_data_as_of(
        self,
        as_of_date: Union[str, pd.Timestamp],
        symbols: Optional[List[str]] = None,
    ) -> Dict[str, pd.Series]:
        """
        Get point-in-time DAILY close prices (for Fast Risk-Off detection)
        
        This method returns daily close prices up to as_of_date for specified symbols.
        This is critical for Fast Risk-Off detection which requires daily data
        to detect rapid market shocks.
        
        Args:
            as_of_date: Cut-off date
            symbols: List of symbols to extract (e.g., ['^GSPC', '^VIX', 'QQQ'])
                    If None, returns all symbols
        
        Returns:
            Dict mapping symbol → daily close price Series
        
        Raises:
            RuntimeError: If daily data not loaded yet
        
        Examples:
            >>> preprocessor.load_and_prepare()
            >>> daily_prices = preprocessor.get_daily_data_as_of(
            ...     as_of_date='2024-02-01',
            ...     symbols=['^GSPC', '^VIX', 'QQQ']
            ... )
            >>> vix_daily = daily_prices['^VIX']
        """
        if self.daily_data is None:
            raise RuntimeError("Daily data not loaded. Call load_and_prepare() first.")

        # Get symbols to extract
        symbols_to_extract = symbols if symbols is not None else list(self.daily_data.keys())

        # Extract daily close prices via O(log T) binary search
        daily_prices = {}
        for symbol in symbols_to_extract:
            df = self.daily_data.get(symbol)
            if df is None or df.empty or "close" not in df.columns:
                continue

            idx = df.index
            if not isinstance(idx, pd.DatetimeIndex):
                idx = pd.to_datetime(idx)
                df = df.set_axis(idx)
            if not idx.is_monotonic_increasing:
                df = df.sort_index()
                idx = df.index

            hi = _searchsorted_index(idx, as_of_date, side="right")
            if hi > 0:
                daily_prices[symbol] = df.iloc[:hi]["close"]

        return daily_prices

    def has_sufficient_history(
        self,
        as_of_date: Union[str, pd.Timestamp],
        min_weeks: Optional[int] = None,
    ) -> bool:
        """
        Check if sufficient history exists as of date

        Args:
            as_of_date: Date to check
            min_weeks: Minimum weeks required (defaults to config setting)

        Returns:
            True if all symbols have sufficient history

        Raises:
            RuntimeError: If data not loaded yet
        """
        if self.weekly_data is None:
            raise RuntimeError("Data not loaded. Call load_and_prepare() first.")

        if min_weeks is None:
            min_weeks = self.config.history.minimum_history_weeks

        is_valid, _ = validate_sufficient_history(
            data=self.weekly_data,
            min_periods=min_weeks,
            as_of_date=as_of_date,
        )

        return is_valid

    def get_available_date_range(self) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """
        Get available date range after alignment

        Returns:
            (start_date, end_date)

        Raises:
            RuntimeError: If data not loaded yet
        """
        if self.common_dates is None or len(self.common_dates) == 0:
            raise RuntimeError("Data not loaded. Call load_and_prepare() first.")

        return self.common_dates[0], self.common_dates[-1]

    def get_weekly_returns(
        self,
        as_of_date: Optional[Union[str, pd.Timestamp]] = None,
        lookback_periods: Optional[int] = None,
    ) -> Dict[str, pd.Series]:
        """
        Calculate weekly returns for all symbols

        Args:
            as_of_date: Optional cut-off date
            lookback_periods: Optional lookback window

        Returns:
            Dict mapping symbol → returns Series

        Raises:
            RuntimeError: If data not loaded yet
        """
        if self.weekly_data is None:
            raise RuntimeError("Data not loaded. Call load_and_prepare() first.")

        if lookback_periods is not None and lookback_periods <= 0:
            return {
                symbol: pd.Series(dtype=np.float64, index=df.index[0:0], name="close")
                for symbol, df in self.weekly_data.items()
            }

        returns: Dict[str, pd.Series] = {}

        for symbol, df in self.weekly_data.items():
            n = len(df)
            if n == 0:
                returns[symbol] = pd.Series(dtype=np.float64, index=df.index[0:0], name="close")
                continue

            idx = df.index
            if as_of_date is not None:
                if not isinstance(idx, pd.DatetimeIndex):
                    idx = pd.to_datetime(idx)
                    df = df.set_axis(idx)
                if not idx.is_monotonic_increasing:
                    df = df.sort_index()
                    idx = df.index
                hi = _searchsorted_index(idx, as_of_date, side="right")
            else:
                hi = n

            if hi == 0:
                returns[symbol] = pd.Series(dtype=np.float64, index=idx[0:0], name="close")
                continue

            if lookback_periods is not None:
                lo = max(0, hi - (lookback_periods + 1))
            else:
                lo = 0

            if hi - lo <= 1:
                returns[symbol] = pd.Series(
                    dtype=np.float64,
                    index=idx[lo + 1 : hi],
                    name="close",
                )
                continue

            close_arr = df["close"].to_numpy(dtype=np.float64, copy=False)[lo:hi]
            prev = close_arr[:-1]
            curr = close_arr[1:]
            ret_arr = np.empty(len(curr), dtype=np.float64)
            nz = prev != 0.0
            ret_arr[nz] = (curr[nz] - prev[nz]) / prev[nz]
            if not nz.all():
                z = ~nz
                ret_arr[z] = np.where(curr[z] == 0.0, np.nan, np.sign(curr[z]) * np.inf)
            sub_idx = pd.DatetimeIndex(
                idx.asi8[lo + 1 : hi].view(f"datetime64[{idx.unit}]"),
                tz=idx.tz,
                name=idx.name,
            )
            returns[symbol] = pd.Series(ret_arr, index=sub_idx, name="close", copy=False)

        return returns


if __name__ == "__main__":
    """Quick test of data preprocessor"""
    
    print("Testing DataPreprocessor module...")
    print("=" * 60)
    
    # Test with minimal setup
    from config_loader import load_config
    
    try:
        # Load config
        config = load_config("src/strategies/AdaptiveRotationConf_v1.2.1.yaml")
        print(f"[OK] Config loaded: {config.strategy.name}")
        
        # Initialize preprocessor
        preprocessor = DataPreprocessor(config)
        print(f"[OK] Preprocessor initialized")
        
        # Load and prepare data
        print("\nLoading and preparing data...")
        preprocessor.load_and_prepare()
        
        # Get date range
        start, end = preprocessor.get_available_date_range()
        print(f"\n[OK] Data range: {start.date()} to {end.date()}")
        
        # Test point-in-time slice
        test_date = "2024-02-01"
        data_slice = preprocessor.get_data_as_of(test_date, lookback_periods=26)
        print(f"\n[OK] Point-in-time slice as of {test_date}:")
        for symbol in list(data_slice.keys())[:3]:
            df = data_slice[symbol]
            print(f"  - {symbol}: {len(df)} periods, last date {df.index[-1].date()}")
        
        # Check sufficient history
        has_history = preprocessor.has_sufficient_history(test_date)
        print(f"\n[OK] Sufficient history as of {test_date}: {has_history}")
        
        print(f"\n{'='*60}")
        print("[PASS] DataPreprocessor test complete!")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
