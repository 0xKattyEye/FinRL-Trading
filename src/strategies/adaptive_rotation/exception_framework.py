"""
Exception Framework
===================

Detects exceptional assets that qualify for special treatment in portfolio.

Key Concepts:
- M/K Persistence: M triggers in last K weeks (original rule)
- Strong Signal: Single trigger with high Z-score AND strong returns (new rule)
- Exception assets get priority slots and weight multiplier

Author: Adaptive Rotation Strategy Team
Version: 1.2.1
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from .config_loader import AdaptiveRotationConfig


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ExceptionCandidate:
    """Exception detection result for a single asset"""
    symbol: str
    trigger_count: int          # Number of triggers in lookback window
    lookback_weeks: int         # Window size (K)
    recent_zscores: List[float] # Z-scores in lookback window
    trigger_dates: List[str]    # Dates when threshold was exceeded
    qualifies: bool             # Whether asset qualifies as exception
    
    # Thresholds
    z_threshold: float = 2.5
    min_trigger_count: int = 2  # M
    
    # Latest metrics
    latest_zscore: float = 0.0
    
    # Strong signal rule (optional)
    strong_signal_qualified: bool = False
    strong_signal_zscore: Optional[float] = None
    strong_signal_return: Optional[float] = None
    strong_signal_benchmark_return: Optional[float] = None
    strong_signal_reason: Optional[str] = None
    
    def __post_init__(self):
        """Validate candidate"""
        # Qualifies if either persistence rule OR strong signal rule is met
        persistence_qualified = self.trigger_count >= self.min_trigger_count
        self.qualifies = persistence_qualified or self.strong_signal_qualified


@dataclass
class ExceptionDetectionResult:
    """Complete exception detection result"""
    exceptions: List[ExceptionCandidate]    # Qualified exceptions
    candidates: Dict[str, ExceptionCandidate]  # All checked assets
    as_of_date: pd.Timestamp
    
    # Detection parameters
    z_threshold: float
    lookback_weeks: int
    min_trigger_count: int
    
    def get_qualified_symbols(self) -> List[str]:
        """Get list of qualified exception symbols"""
        return [exc.symbol for exc in self.exceptions]
    
    def get_candidate(self, symbol: str) -> Optional[ExceptionCandidate]:
        """Get candidate info for a specific symbol"""
        return self.candidates.get(symbol)
    
    def has_exceptions(self) -> bool:
        """Check if any exceptions were found"""
        return len(self.exceptions) > 0


# ============================================================================
# Internal Indexing & Vectorized Helpers
# ============================================================================

def _index_as_int64(idx: pd.Index) -> Optional[Tuple[np.ndarray, str]]:
    """Return (int64 native-unit array, unit str) for DatetimeIndex, else None."""
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    return idx.asi8, idx.unit


def _timestamp_to_unit_int64(ts: pd.Timestamp, unit: str) -> Optional[int]:
    """Convert Timestamp to int64 in ``unit`` when tz-compatible, else None."""
    if pd.isna(ts):
        return None
    try:
        return int(np.datetime64(ts.to_datetime64(), unit).astype(np.int64))
    except Exception:
        return None


def _slice_series_as_of(
    series: pd.Series,
    as_of_date: Optional[pd.Timestamp],
) -> pd.Series:
    """Return series sorted chronologically and truncated to <= as_of_date with O(log T) fast path."""
    if series is None or len(series) == 0:
        return series.iloc[0:0] if series is not None else pd.Series(dtype=np.float64)

    idx = series.index
    if not idx.is_monotonic_increasing:
        series = series.sort_index()
        idx = series.index

    if as_of_date is None:
        return series

    if isinstance(idx, pd.DatetimeIndex):
        unit = idx.unit
        if isinstance(as_of_date, pd.Timestamp) and as_of_date.tzinfo is None and idx.tz is None:
            val = _timestamp_to_unit_int64(as_of_date, unit)
            if val is not None:
                hi = int(np.searchsorted(idx.asi8, val, side="right"))
                return series if hi == len(series) else series.iloc[:hi]
        if isinstance(as_of_date, pd.Timestamp) and as_of_date.tzinfo is not None and idx.tz is not None:
            ts_u = as_of_date.tz_convert(idx.tz)
            val = _timestamp_to_unit_int64(ts_u, unit)
            if val is not None:
                hi = int(np.searchsorted(idx.asi8, val, side="right"))
                return series if hi == len(series) else series.iloc[:hi]
        ts_naive = as_of_date.tz_convert("UTC").tz_localize(None) if as_of_date.tzinfo is not None else as_of_date
        val = _timestamp_to_unit_int64(ts_naive, unit)
        if val is not None:
            idx_cmp = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
            hi = int(np.searchsorted(idx_cmp.asi8, val, side="right"))
            return series if hi == len(series) else series.iloc[:hi]

    return series[series.index <= as_of_date]


class _PreparedPriceSeries:
    """Pre-indexed, deduplicated, sorted, and date-bounded price series using zero-copy NumPy slices."""

    __slots__ = ("idx_i8", "unit", "vals", "raw_index")

    def __init__(self, series: pd.Series, as_of_date: Optional[pd.Timestamp] = None):
        n = len(series)
        if n == 0:
            self.idx_i8 = np.empty(0, dtype=np.int64)
            self.unit = "ns"
            self.vals = np.empty(0, dtype=np.float64)
            self.raw_index = series.index
            return

        idx = series.index
        fast_done = False
        if isinstance(idx, pd.DatetimeIndex) and idx.is_monotonic_increasing and idx.is_unique:
            unit = idx.unit
            if as_of_date is None:
                hi = n
                ok = True
            elif isinstance(as_of_date, pd.Timestamp) and as_of_date.tzinfo is None and idx.tz is None:
                val = _timestamp_to_unit_int64(as_of_date, unit)
                hi = int(np.searchsorted(idx.asi8, val, side="right")) if val is not None else -1
                ok = hi >= 0
            elif isinstance(as_of_date, pd.Timestamp) and as_of_date.tzinfo is not None and idx.tz is not None:
                val = _timestamp_to_unit_int64(as_of_date.tz_convert(idx.tz), unit)
                hi = int(np.searchsorted(idx.asi8, val, side="right")) if val is not None else -1
                ok = hi >= 0
            else:
                ok = False
                hi = 0

            if ok:
                idx_i8 = idx.asi8
                if idx.tz is not None:
                    idx_i8 = idx.tz_convert("UTC").tz_localize(None).asi8
                self.idx_i8 = idx_i8[:hi]
                self.unit = unit
                try:
                    self.vals = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)[:hi]
                except (TypeError, ValueError):
                    self.vals = np.full(hi, np.nan, dtype=np.float64)
                self.raw_index = idx if hi == n else None
                fast_done = True

        if not fast_done:
            sliced = _slice_series_as_of(series, as_of_date)
            if not sliced.index.is_unique:
                sliced = sliced[~sliced.index.duplicated(keep="last")]
            if not sliced.index.is_monotonic_increasing:
                sliced = sliced.sort_index()
            if isinstance(sliced.index, pd.DatetimeIndex) and sliced.index.tz is not None:
                sliced = sliced.set_axis(sliced.index.tz_convert("UTC").tz_localize(None))
            self.raw_index = sliced.index
            meta = _index_as_int64(sliced.index)
            if meta is not None:
                self.idx_i8, self.unit = meta
            else:
                self.idx_i8, self.unit = None, None
            try:
                self.vals = sliced.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            except (TypeError, ValueError):
                self.vals = np.full(len(sliced), np.nan, dtype=np.float64)


def _eval_strong_signal_prepared(
    latest_zscore: float,
    asset_prep: Optional[_PreparedPriceSeries],
    bench_prep: Optional[_PreparedPriceSeries],
    z_threshold: float = 3.5,
    return_multiplier: float = 1.5,
    return_lookback_weeks: int = 12,
    require_positive_return: bool = True,
) -> Tuple[bool, Optional[float], Optional[float], Optional[str]]:
    """Evaluate strong signal rule on pre-prepared price series."""
    if latest_zscore is None or not np.isfinite(latest_zscore):
        return False, None, None, "Invalid Z-score (NaN or non-finite)"
    if latest_zscore < z_threshold:
        return False, None, None, f"Z-score {latest_zscore:.2f} < {z_threshold}"

    if return_lookback_weeks < 1 or asset_prep is None or bench_prep is None:
        return False, None, None, "Insufficient price data"

    a_vals = asset_prep.vals
    b_vals = bench_prep.vals
    a_idx = asset_prep.idx_i8
    b_idx = bench_prep.idx_i8

    if len(a_vals) < return_lookback_weeks or len(b_vals) < return_lookback_weeks:
        return False, None, None, "Insufficient overlapping price data"

    if a_idx is not None and b_idx is not None and asset_prep.unit == bench_prep.unit:
        # Fast O(L log T) path when benchmark's last L dates are all present in asset
        target = b_idx[-return_lookback_weeks:]
        pos = np.searchsorted(a_idx, target)
        if len(a_idx) > 0 and int(pos.max()) < len(a_idx) and np.array_equal(a_idx[pos], target):
            a_pos_start = int(pos[0])
            a_pos_end = int(pos[-1])
            b_pos_start = len(b_vals) - return_lookback_weeks
            b_pos_end = len(b_vals) - 1
        else:
            # Exact C-speed sorted intersection fallback
            common, a_comm, b_comm = np.intersect1d(
                a_idx, b_idx, assume_unique=True, return_indices=True
            )
            if len(common) < return_lookback_weeks:
                return False, None, None, "Insufficient overlapping price data"
            a_pos_start = int(a_comm[-return_lookback_weeks])
            a_pos_end = int(a_comm[-1])
            b_pos_start = int(b_comm[-return_lookback_weeks])
            b_pos_end = int(b_comm[-1])
    else:
        common_dates = asset_prep.raw_index.intersection(bench_prep.raw_index).sort_values()
        if len(common_dates) < return_lookback_weeks:
            return False, None, None, "Insufficient overlapping price data"
        window_dates = common_dates[-return_lookback_weeks:]
        a_locs = asset_prep.raw_index.get_indexer(window_dates)
        b_locs = bench_prep.raw_index.get_indexer(window_dates)
        if (a_locs < 0).any() or (b_locs < 0).any():
            return False, None, None, "Insufficient overlapping price data"
        a_pos_start = int(a_locs[0])
        a_pos_end = int(a_locs[-1])
        b_pos_start = int(b_locs[0])
        b_pos_end = int(b_locs[-1])

    asset_current = float(a_vals[a_pos_end])
    asset_past = float(a_vals[a_pos_start])
    benchmark_current = float(b_vals[b_pos_end])
    benchmark_past = float(b_vals[b_pos_start])

    if not (
        np.isfinite(asset_current)
        and np.isfinite(asset_past)
        and np.isfinite(benchmark_current)
        and np.isfinite(benchmark_past)
    ):
        return False, None, None, "Missing or non-finite price data"

    if asset_past <= 0.0 or benchmark_past <= 0.0:
        return False, None, None, "Non-positive past price"

    asset_return = (asset_current - asset_past) / asset_past
    benchmark_return = (benchmark_current - benchmark_past) / benchmark_past

    if not (np.isfinite(asset_return) and np.isfinite(benchmark_return)):
        return False, None, None, "Non-finite return value"

    if require_positive_return and asset_return <= 0.0:
        return False, asset_return, benchmark_return, f"Negative return {asset_return:.2%}"

    required_return = return_multiplier * benchmark_return
    if asset_return <= required_return:
        return (
            False,
            asset_return,
            benchmark_return,
            f"Return {asset_return:.2%} <= {return_multiplier}x benchmark {benchmark_return:.2%}",
        )

    reason = f"Z={latest_zscore:.2f}, Return={asset_return:.2%} > {return_multiplier}x{benchmark_return:.2%}"
    return True, asset_return, benchmark_return, reason


def _exception_sort_key(cand: ExceptionCandidate) -> Tuple[bool, float]:
    """Total-order sort key putting finite Z-scores descending and NaN deterministically last."""
    z = cand.latest_zscore
    if isinstance(z, (float, np.floating)) and np.isfinite(z):
        return (True, float(z))
    return (False, float("-inf"))


# ============================================================================
# Exception Detection Logic
# ============================================================================

def check_strong_signal_rule(
    symbol: str,
    latest_zscore: float,
    asset_prices: pd.Series,
    benchmark_prices: pd.Series,
    z_threshold: float = 3.5,
    return_multiplier: float = 1.5,
    return_lookback_weeks: int = 12,
    require_positive_return: bool = True,
) -> Tuple[bool, Optional[float], Optional[float], Optional[str]]:
    """
    Check if asset qualifies under strong signal rule
    
    Strong signal rule requires:
    1. Current Z-score > z_threshold (e.g., 3.5)
    2. 12-week return > multiplier * benchmark 12-week return
    3. Optionally: 12-week return > 0 (positive absolute return)
    
    Args:
        symbol: Asset symbol
        latest_zscore: Current Z-score
        asset_prices: Price series for the asset
        benchmark_prices: Price series for benchmark (e.g., QQQ)
        z_threshold: Z-score threshold (default 3.5)
        return_multiplier: Return multiplier (default 1.5)
        return_lookback_weeks: Lookback period in weeks (default 12)
        require_positive_return: Require positive absolute return (default True)
    
    Returns:
        Tuple of (qualified, asset_return, benchmark_return, reason)
    """
    # Check Z-score threshold before touching price series
    if latest_zscore is None or not np.isfinite(latest_zscore):
        return False, None, None, "Invalid Z-score (NaN or non-finite)"
    if latest_zscore < z_threshold:
        return False, None, None, f"Z-score {latest_zscore:.2f} < {z_threshold}"

    if return_lookback_weeks < 1 or asset_prices is None or benchmark_prices is None:
        return False, None, None, "Insufficient price data"

    asset_prep = _PreparedPriceSeries(asset_prices)
    bench_prep = _PreparedPriceSeries(benchmark_prices)
    return _eval_strong_signal_prepared(
        float(latest_zscore),
        asset_prep,
        bench_prep,
        z_threshold=z_threshold,
        return_multiplier=return_multiplier,
        return_lookback_weeks=return_lookback_weeks,
        require_positive_return=require_positive_return,
    )


def count_triggers_in_window(
    zscores: pd.Series,
    threshold: float,
    lookback_periods: int,
) -> Tuple[int, List[pd.Timestamp]]:
    """
    Count how many times Z-score exceeded threshold in lookback window
    
    Args:
        zscores: Z-score time series
        threshold: Threshold value
        lookback_periods: Lookback window size
    
    Returns:
        Tuple of (trigger_count, trigger_dates)
    
    Examples:
        >>> zscores = pd.Series([1.0, 2.6, 2.7, 1.5], index=dates)
        >>> count, dates = count_triggers_in_window(zscores, 2.5, 4)
        >>> print(f"Triggers: {count}")
    """
    if lookback_periods <= 0 or zscores is None or len(zscores) == 0:
        return 0, []

    arr = zscores.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    n = len(arr)
    start = max(0, n - lookback_periods)
    positions = np.flatnonzero(arr[start:] > threshold)
    count = len(positions)
    if count == 0:
        return 0, []
    return count, zscores.index[start + positions].tolist()


def check_mk_persistence(
    zscores: pd.Series,
    threshold: float,
    lookback_periods: int,
    min_trigger_count: int,
) -> bool:
    """
    Check M/K persistence rule
    
    Args:
        zscores: Z-score time series
        threshold: Threshold value
        lookback_periods: K (window size)
        min_trigger_count: M (minimum triggers)
    
    Returns:
        True if M/K rule is satisfied
    
    Examples:
        >>> # 2 out of 4 rule
        >>> qualifies = check_mk_persistence(zscores, 2.5, 4, 2)
    """
    if min_trigger_count <= 0:
        return True
    if lookback_periods <= 0 or zscores is None or len(zscores) == 0:
        return False

    arr = zscores.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
    start = max(0, len(arr) - lookback_periods)
    return int(np.count_nonzero(arr[start:] > threshold)) >= min_trigger_count


def check_asset_exception(
    symbol: str,
    zscores: pd.Series,
    z_threshold: float,
    lookback_weeks: int,
    min_trigger_count: int,
    as_of_date: Optional[pd.Timestamp] = None,
    # Strong signal parameters (optional)
    asset_prices: Optional[pd.Series] = None,
    benchmark_prices: Optional[pd.Series] = None,
    strong_signal_enabled: bool = False,
    strong_signal_z_threshold: float = 3.5,
    strong_signal_return_multiplier: float = 1.5,
    strong_signal_return_lookback: int = 12,
    strong_signal_require_positive: bool = True,
) -> ExceptionCandidate:
    """
    Check if a single asset qualifies as exception
    
    Checks both:
    1. Original M/K persistence rule
    2. New strong signal rule (if enabled)
    
    Args:
        symbol: Asset symbol
        zscores: Historical Z-score series
        z_threshold: Z-score threshold for persistence rule
        lookback_weeks: K (window size) for persistence rule
        min_trigger_count: M (minimum triggers) for persistence rule
        as_of_date: Current date (uses last date if None)
        
        # Strong signal parameters
        asset_prices: Price series for asset (required for strong signal)
        benchmark_prices: Price series for benchmark (required for strong signal)
        strong_signal_enabled: Enable strong signal rule
        strong_signal_z_threshold: Z-score threshold for strong signal (default 3.5)
        strong_signal_return_multiplier: Return multiplier (default 1.5)
        strong_signal_return_lookback: Return lookback weeks (default 12)
        strong_signal_require_positive: Require positive return (default True)
    
    Returns:
        ExceptionCandidate object
    
    Examples:
        >>> candidate = check_asset_exception(
        ...     "AAPL",
        ...     aapl_zscores,
        ...     z_threshold=2.5,
        ...     lookback_weeks=4,
        ...     min_trigger_count=2
        ... )
        >>> print(f"Qualifies: {candidate.qualifies}")
    """
    return _check_asset_exception_impl(
        symbol=symbol,
        zscores=zscores,
        z_threshold=z_threshold,
        lookback_weeks=lookback_weeks,
        min_trigger_count=min_trigger_count,
        as_of_date=as_of_date,
        asset_prices=asset_prices,
        bench_prep=None,
        benchmark_prices=benchmark_prices,
        strong_signal_enabled=strong_signal_enabled,
        strong_signal_z_threshold=strong_signal_z_threshold,
        strong_signal_return_multiplier=strong_signal_return_multiplier,
        strong_signal_return_lookback=strong_signal_return_lookback,
        strong_signal_require_positive=strong_signal_require_positive,
    )


def _check_asset_exception_impl(
    symbol: str,
    zscores: pd.Series,
    z_threshold: float,
    lookback_weeks: int,
    min_trigger_count: int,
    as_of_date: Optional[pd.Timestamp] = None,
    asset_prices: Optional[pd.Series] = None,
    bench_prep: Optional[_PreparedPriceSeries] = None,
    benchmark_prices: Optional[pd.Series] = None,
    strong_signal_enabled: bool = False,
    strong_signal_z_threshold: float = 3.5,
    strong_signal_return_multiplier: float = 1.5,
    strong_signal_return_lookback: int = 12,
    strong_signal_require_positive: bool = True,
    as_of_cache: Optional[Dict[str, int]] = None,
) -> ExceptionCandidate:
    """Zero-Series-slice fast path for single-asset exception check."""
    n_total = len(zscores)
    if n_total == 0:
        n_z = 0
        z_arr = np.empty(0, dtype=np.float64)
        z_idx = zscores.index
        latest_zscore = 0.0
    else:
        z_idx = zscores.index
        z_arr = zscores.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        if as_of_date is None:
            n_z = n_total
        elif isinstance(z_idx, pd.DatetimeIndex) and z_idx.is_monotonic_increasing:
            unit = z_idx.unit
            if as_of_cache is not None:
                cutoff_i8 = as_of_cache.get(unit)
                if cutoff_i8 is None:
                    ts_naive = as_of_date.tz_convert("UTC").tz_localize(None) if as_of_date.tzinfo is not None else as_of_date
                    cutoff_i8 = _timestamp_to_unit_int64(ts_naive, unit)
                    if cutoff_i8 is not None:
                        as_of_cache[unit] = cutoff_i8
            else:
                ts_naive = as_of_date.tz_convert("UTC").tz_localize(None) if as_of_date.tzinfo is not None else as_of_date
                cutoff_i8 = _timestamp_to_unit_int64(ts_naive, unit)

            if cutoff_i8 is not None:
                idx_i8 = z_idx.asi8 if z_idx.tz is None else z_idx.tz_convert("UTC").tz_localize(None).asi8
                n_z = int(np.searchsorted(idx_i8, cutoff_i8, side="right"))
            else:
                z_sliced = _slice_series_as_of(zscores, as_of_date)
                n_z = len(z_sliced)
                z_arr = z_sliced.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                z_idx = z_sliced.index
        else:
            z_sliced = _slice_series_as_of(zscores, as_of_date)
            n_z = len(z_sliced)
            z_arr = z_sliced.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            z_idx = z_sliced.index

        latest_zscore = float(z_arr[n_z - 1]) if n_z > 0 else 0.0

    trigger_count = 0
    trigger_date_strs: List[str] = []
    recent_zscores: List[float] = []

    if lookback_weeks > 0 and n_z >= lookback_weeks:
        start = n_z - lookback_weeks
        win_arr = z_arr[start:n_z]
        recent_zscores = win_arr.tolist()
        trig_pos = np.flatnonzero(win_arr > z_threshold)
        trigger_count = len(trig_pos)
        if trigger_count > 0:
            if isinstance(z_idx, pd.DatetimeIndex):
                unit = z_idx.unit
                trig_i8 = z_idx.asi8[start + trig_pos]
                trig_dates = pd.DatetimeIndex(trig_i8.view(f"datetime64[{unit}]"), tz=z_idx.tz)
                trigger_date_strs = trig_dates.strftime("%Y-%m-%d").tolist()
            else:
                trigger_date_strs = [
                    d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
                    for d in z_idx[start + trig_pos].tolist()
                ]

    strong_qualified = False
    strong_return = None
    strong_benchmark_return = None
    strong_reason = None

    # Short-circuit before slicing/sorting price series when Z-threshold cannot pass
    if strong_signal_enabled and asset_prices is not None and (bench_prep is not None or benchmark_prices is not None):
        if np.isfinite(latest_zscore) and latest_zscore >= strong_signal_z_threshold:
            b_prep = bench_prep if bench_prep is not None else _PreparedPriceSeries(benchmark_prices, as_of_date)
            a_prep = _PreparedPriceSeries(asset_prices, as_of_date)
            strong_qualified, strong_return, strong_benchmark_return, strong_reason = (
                _eval_strong_signal_prepared(
                    latest_zscore,
                    a_prep,
                    b_prep,
                    z_threshold=strong_signal_z_threshold,
                    return_multiplier=strong_signal_return_multiplier,
                    return_lookback_weeks=strong_signal_return_lookback,
                    require_positive_return=strong_signal_require_positive,
                )
            )

    return ExceptionCandidate(
        symbol=symbol,
        trigger_count=trigger_count,
        lookback_weeks=lookback_weeks,
        recent_zscores=recent_zscores,
        trigger_dates=trigger_date_strs,
        qualifies=(trigger_count >= min_trigger_count) or strong_qualified,
        z_threshold=z_threshold,
        min_trigger_count=min_trigger_count,
        latest_zscore=latest_zscore,
        strong_signal_qualified=strong_qualified,
        strong_signal_zscore=latest_zscore if strong_qualified else None,
        strong_signal_return=strong_return,
        strong_signal_benchmark_return=strong_benchmark_return,
        strong_signal_reason=strong_reason,
    )


# ============================================================================
# Batch Exception Detection
# ============================================================================

def find_exceptions_in_pool(
    asset_zscores: Dict[str, pd.Series],
    z_threshold: float,
    lookback_weeks: int,
    min_trigger_count: int,
    as_of_date: Optional[pd.Timestamp] = None,
    candidate_pool: Optional[List[str]] = None,
) -> List[ExceptionCandidate]:
    """
    Scan multiple assets for exceptions
    
    Args:
        asset_zscores: Dict mapping symbol → Z-score series
        z_threshold: Z-score threshold
        lookback_weeks: K (window size)
        min_trigger_count: M (minimum triggers)
        as_of_date: Current date
        candidate_pool: Optional list of symbols to check (checks all if None)
    
    Returns:
        List of ExceptionCandidate objects (only qualified ones)
    
    Examples:
        >>> exceptions = find_exceptions_in_pool(
        ...     {"AAPL": aapl_z, "MSFT": msft_z},
        ...     z_threshold=2.5,
        ...     lookback_weeks=4,
        ...     min_trigger_count=2
        ... )
        >>> print(f"Found {len(exceptions)} exceptions")
    """
    exceptions: List[ExceptionCandidate] = []

    if candidate_pool is not None:
        symbols_to_check = list(dict.fromkeys(candidate_pool))
    else:
        symbols_to_check = list(asset_zscores.keys())

    as_of_cache: Dict[str, int] = {}
    for symbol in symbols_to_check:
        zscores = asset_zscores.get(symbol)
        if zscores is None:
            continue

        candidate = _check_asset_exception_impl(
            symbol,
            zscores,
            z_threshold,
            lookback_weeks,
            min_trigger_count,
            as_of_date,
            as_of_cache=as_of_cache,
        )

        if candidate.qualifies:
            exceptions.append(candidate)

    exceptions.sort(key=_exception_sort_key, reverse=True)
    return exceptions


def check_all_candidates(
    asset_zscores: Dict[str, pd.Series],
    z_threshold: float,
    lookback_weeks: int,
    min_trigger_count: int,
    as_of_date: Optional[pd.Timestamp] = None,
    candidate_pool: Optional[List[str]] = None,
    # Strong signal parameters
    asset_prices: Optional[Dict[str, pd.Series]] = None,
    benchmark_prices: Optional[pd.Series] = None,
    strong_signal_enabled: bool = False,
    strong_signal_z_threshold: float = 3.5,
    strong_signal_return_multiplier: float = 1.5,
    strong_signal_return_lookback: int = 12,
    strong_signal_require_positive: bool = True,
) -> Dict[str, ExceptionCandidate]:
    """
    Check all candidates and return full results (qualified and non-qualified)
    
    Args:
        asset_zscores: Dict mapping symbol → Z-score series
        z_threshold: Z-score threshold
        lookback_weeks: K (window size)
        min_trigger_count: M (minimum triggers)
        as_of_date: Current date
        candidate_pool: Optional list of symbols to check
        
        # Strong signal parameters
        asset_prices: Dict mapping symbol → price series
        benchmark_prices: Benchmark price series (e.g., QQQ)
        strong_signal_enabled: Enable strong signal rule
        strong_signal_z_threshold: Z-score threshold for strong signal
        strong_signal_return_multiplier: Return multiplier
        strong_signal_return_lookback: Return lookback weeks
        strong_signal_require_positive: Require positive return
    
    Returns:
        Dict mapping symbol → ExceptionCandidate
    """
    candidates: Dict[str, ExceptionCandidate] = {}

    if candidate_pool is not None:
        symbols_to_check = list(dict.fromkeys(candidate_pool))
    else:
        symbols_to_check = list(asset_zscores.keys())

    # Pre-slice and pre-index benchmark ONCE across the entire candidate pool
    bench_prep: Optional[_PreparedPriceSeries] = (
        _PreparedPriceSeries(benchmark_prices, as_of_date)
        if strong_signal_enabled and benchmark_prices is not None
        else None
    )

    as_of_cache: Dict[str, int] = {}
    for symbol in symbols_to_check:
        zscores = asset_zscores.get(symbol)
        if zscores is None:
            continue

        symbol_prices = asset_prices.get(symbol) if asset_prices is not None else None

        candidate = _check_asset_exception_impl(
            symbol,
            zscores,
            z_threshold,
            lookback_weeks,
            min_trigger_count,
            as_of_date,
            asset_prices=symbol_prices,
            bench_prep=bench_prep,
            strong_signal_enabled=strong_signal_enabled,
            strong_signal_z_threshold=strong_signal_z_threshold,
            strong_signal_return_multiplier=strong_signal_return_multiplier,
            strong_signal_return_lookback=strong_signal_return_lookback,
            strong_signal_require_positive=strong_signal_require_positive,
            as_of_cache=as_of_cache,
        )

        candidates[symbol] = candidate

    return candidates


# ============================================================================
# High-Level API
# ============================================================================

class ExceptionDetector:
    """
    Detects exceptional assets using M/K persistence rule
    
    Examples:
        >>> detector = ExceptionDetector(
        ...     z_threshold=2.5,
        ...     lookback_weeks=4,
        ...     min_trigger_count=2
        ... )
        >>> 
        >>> result = detector.detect_exceptions(
        ...     asset_zscores=zscores_dict,
        ...     as_of_date=pd.Timestamp("2024-02-01")
        ... )
        >>> 
        >>> print(f"Found {len(result.exceptions)} exceptions")
        >>> for exc in result.exceptions:
        ...     print(f"  {exc.symbol}: {exc.trigger_count}/{exc.lookback_weeks}")
    """
    
    def __init__(
        self,
        z_threshold: float = 2.5,
        lookback_weeks: int = 4,
        min_trigger_count: int = 2,
        # Strong signal parameters
        strong_signal_enabled: bool = False,
        strong_signal_z_threshold: float = 3.5,
        strong_signal_return_multiplier: float = 1.5,
        strong_signal_return_lookback: int = 12,
        strong_signal_require_positive: bool = True,
    ):
        """
        Initialize exception detector
        
        Args:
            z_threshold: Z-score threshold for persistence rule
            lookback_weeks: K (window size) for persistence rule
            min_trigger_count: M (minimum triggers to qualify) for persistence rule
            
            # Strong signal parameters
            strong_signal_enabled: Enable strong signal single-trigger rule
            strong_signal_z_threshold: Z-score threshold for strong signal (default 3.5)
            strong_signal_return_multiplier: Return multiplier (default 1.5)
            strong_signal_return_lookback: Return lookback weeks (default 12)
            strong_signal_require_positive: Require positive absolute return (default True)
        """
        # Persistence rule parameters
        self.z_threshold = z_threshold
        self.lookback_weeks = lookback_weeks
        self.min_trigger_count = min_trigger_count
        
        # Strong signal parameters
        self.strong_signal_enabled = strong_signal_enabled
        self.strong_signal_z_threshold = strong_signal_z_threshold
        self.strong_signal_return_multiplier = strong_signal_return_multiplier
        self.strong_signal_return_lookback = strong_signal_return_lookback
        self.strong_signal_require_positive = strong_signal_require_positive
    
    def detect_exceptions(
        self,
        asset_zscores: Dict[str, pd.Series],
        as_of_date: pd.Timestamp,
        candidate_pool: Optional[List[str]] = None,
        # Strong signal data (optional)
        asset_prices: Optional[Dict[str, pd.Series]] = None,
        benchmark_prices: Optional[pd.Series] = None,
    ) -> ExceptionDetectionResult:
        """
        Detect all exceptional assets
        
        Checks both:
        1. M/K persistence rule (original)
        2. Strong signal rule (if enabled and price data provided)
        
        Args:
            asset_zscores: Dict mapping symbol → Z-score series
            as_of_date: Current decision date
            candidate_pool: Optional list of symbols to check
            asset_prices: Dict mapping symbol → price series (for strong signal)
            benchmark_prices: Benchmark price series (for strong signal, e.g., QQQ)
        
        Returns:
            ExceptionDetectionResult object
        """
        # Check all candidates
        all_candidates = check_all_candidates(
            asset_zscores,
            self.z_threshold,
            self.lookback_weeks,
            self.min_trigger_count,
            as_of_date,
            candidate_pool,
            # Strong signal parameters
            asset_prices=asset_prices,
            benchmark_prices=benchmark_prices,
            strong_signal_enabled=self.strong_signal_enabled,
            strong_signal_z_threshold=self.strong_signal_z_threshold,
            strong_signal_return_multiplier=self.strong_signal_return_multiplier,
            strong_signal_return_lookback=self.strong_signal_return_lookback,
            strong_signal_require_positive=self.strong_signal_require_positive,
        )
        
        # Filter to qualified exceptions
        exceptions = [
            candidate for candidate in all_candidates.values()
            if candidate.qualifies
        ]
        
        # Sort by latest Z-score (NaN-safe deterministic total order)
        exceptions.sort(key=_exception_sort_key, reverse=True)

        return ExceptionDetectionResult(
            exceptions=exceptions,
            candidates=all_candidates,
            as_of_date=as_of_date,
            z_threshold=self.z_threshold,
            lookback_weeks=self.lookback_weeks,
            min_trigger_count=self.min_trigger_count,
        )

    @classmethod
    def from_config(cls, config: AdaptiveRotationConfig) -> "ExceptionDetector":
        """
        Create detector from configuration

        Args:
            config: Strategy configuration

        Returns:
            ExceptionDetector instance
        """
        exc_cfg = getattr(config, "exception", None)
        strong_signal_cfg = getattr(exc_cfg, "strong_signal", None) if exc_cfg is not None else None

        if strong_signal_cfg is not None:
            strong_signal_enabled = getattr(strong_signal_cfg, "enabled", False)
            strong_signal_z_threshold = getattr(strong_signal_cfg, "z_threshold", 3.5)
            strong_signal_return_multiplier = getattr(strong_signal_cfg, "return_multiplier", 1.5)
            strong_signal_return_lookback = getattr(strong_signal_cfg, "return_lookback_weeks", 12)
            strong_signal_require_positive = getattr(strong_signal_cfg, "require_positive_return", True)
        else:
            strong_signal_enabled = False
            strong_signal_z_threshold = 3.5
            strong_signal_return_multiplier = 1.5
            strong_signal_return_lookback = 12
            strong_signal_require_positive = True

        return cls(
            z_threshold=getattr(exc_cfg, "z_threshold", 2.5) if exc_cfg is not None else 2.5,
            lookback_weeks=getattr(exc_cfg, "lookback_weeks", 4) if exc_cfg is not None else 4,
            min_trigger_count=getattr(exc_cfg, "min_trigger_count", 2) if exc_cfg is not None else 2,
            strong_signal_enabled=strong_signal_enabled,
            strong_signal_z_threshold=strong_signal_z_threshold,
            strong_signal_return_multiplier=strong_signal_return_multiplier,
            strong_signal_return_lookback=strong_signal_return_lookback,
            strong_signal_require_positive=strong_signal_require_positive,
        )


if __name__ == "__main__":
    """Quick test of exception detection"""
    
    print("Testing Exception Detection")
    print("=" * 60)
    
    # Create sample data
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="W-FRI")
    
    # Asset with consistent high Z-scores (should qualify)
    strong_asset = pd.Series(
        [2.6, 2.7, 2.8, 2.9, 2.7, 2.6] + [2.0] * (len(dates) - 6),
        index=dates
    )
    
    # Asset with sporadic high Z-scores (should NOT qualify - only 1 trigger)
    sporadic_asset = pd.Series(
        [2.6, 2.0, 2.1, 2.2] + [1.5] * (len(dates) - 4),
        index=dates
    )
    
    # Asset with moderate Z-scores (should NOT qualify)
    moderate_asset = pd.Series(
        [2.0, 2.1, 2.2, 2.3] + [1.8] * (len(dates) - 4),
        index=dates
    )
    
    zscores_dict = {
        "STRONG": strong_asset,
        "SPORADIC": sporadic_asset,
        "MODERATE": moderate_asset,
    }
    
    # Test detection
    detector = ExceptionDetector(
        z_threshold=2.5,
        lookback_weeks=4,
        min_trigger_count=2
    )
    
    test_date = pd.Timestamp("2024-02-01")
    
    result = detector.detect_exceptions(
        asset_zscores=zscores_dict,
        as_of_date=test_date
    )
    
    print(f"\n[Test Date: {test_date.date()}]")
    print(f"\nDetection Parameters:")
    print(f"  Z-threshold: {result.z_threshold}")
    print(f"  Lookback: {result.lookback_weeks} weeks")
    print(f"  Min triggers: {result.min_trigger_count}")
    
    print(f"\nQualified Exceptions ({len(result.exceptions)}):")
    for exc in result.exceptions:
        print(f"  {exc.symbol}")
        print(f"    Triggers: {exc.trigger_count}/{exc.lookback_weeks}")
        print(f"    Latest Z-score: {exc.latest_zscore:.2f}")
        print(f"    Trigger Dates: {exc.trigger_dates}")
    
    print(f"\nAll Candidates:")
    for symbol, candidate in result.candidates.items():
        status = "✓ QUALIFIED" if candidate.qualifies else "✗ Not Qualified"
        print(f"  {symbol}: {candidate.trigger_count}/{candidate.lookback_weeks} {status}")
    
    print(f"\n{'='*60}")
    print("[PASS] Exception detection test complete!")
