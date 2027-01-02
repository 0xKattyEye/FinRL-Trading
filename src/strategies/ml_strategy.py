"""
Machine Learning Strategy Module
===============================

Implements ML-based stock selection strategies:
- Supervised learning for stock selection
- Feature engineering
- Model training and prediction
- Sector-neutral portfolio construction
- Multiple weight allocation methods:
  * Equal weight: 等权重分配（默认）
  * Min variance: 最小方差权重分配（自动使用基本面数据中的 adj_close_q）

  Usage:
      # 使用等权重
      result = strategy.generate_weights(
          data_dict,
          prediction_mode='single',
          weight_method='equal'
      )
      
      # 使用最小方差权重（自动使用基本面数据中的 adj_close_q 列计算）
      data_dict = {
          'fundamentals': fundamentals_df  # 必须包含 adj_close_q 列
      }
      result = strategy.generate_weights(
          data_dict,
          prediction_mode='single',
          weight_method='min_variance',
          lookback_periods=8  # 回溯季度数（默认8，即2年）
      )
      
      # 也可以使用日度价格数据
      data_dict = {
          'fundamentals': fundamentals_df,
          'prices': prices_df  # 包含 ['date', 'tic', 'close']
      }
      result = strategy.generate_weights(
          data_dict,
          prediction_mode='single',
          weight_method='min_variance',
          lookback_periods=252  # 回溯交易日数
      )
"""

import logging
import warnings
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
from scipy.optimize import minimize

import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
src_root = os.path.join(project_root, 'src')
if src_root not in sys.path:
    sys.path.insert(0, src_root)
from src.strategies.base_strategy import BaseStrategy, StrategyConfig, StrategyResult
from src.data.data_fetcher import fetch_sp500_tickers, fetch_fundamental_data

logger = logging.getLogger(__name__)

# TODO: trade_date is not necessary to be the last quarter date, we should use the next quarter date instead of the last quarter date
class MLStockSelectionStrategy(BaseStrategy):
    """Machine learning based stock selection strategy."""

    def __init__(self, config: StrategyConfig):
        """
        Initialize ML strategy.

        Args:
            config: Strategy configuration
        """
        super().__init__(config)
        if not hasattr(self, 'logger') or self.logger is None:
            self.logger = logger

    @staticmethod
    def _water_fill_arrays(
        weights: np.ndarray,
        caps: np.ndarray,
        target_total: float,
    ) -> np.ndarray:
        """Scale positive weights proportionally to reach ``target_total`` without exceeding ``caps``."""
        n = len(weights)
        result = np.zeros(n, dtype=np.float64)
        if not np.isfinite(target_total) or target_total <= 0.0 or n == 0:
            return result

        active = np.isfinite(weights) & (weights > 0.0)
        if not active.any():
            return result

        eff_caps = np.where(np.isfinite(caps), np.maximum(caps, 0.0), 0.0)
        result[active] = np.minimum(weights[active], eff_caps[active])

        free = active.copy()
        tol = 1e-12
        for _ in range(n + 1):
            if not free.any():
                break
            remaining = target_total - float(result.sum())
            if remaining <= tol:
                break
            free_vals = result[free]
            free_sum = float(free_vals.sum())
            if free_sum <= 0.0:
                break
            proposed = free_vals * ((free_sum + remaining) / free_sum)
            capped_mask = proposed >= eff_caps[free] - tol
            if capped_mask.any():
                cap_positions = np.flatnonzero(free)[capped_mask]
                result[cap_positions] = eff_caps[cap_positions]
                free[cap_positions] = False
            else:
                result[free] = proposed
                break

        return result

    @staticmethod
    def _water_fill_caps(
        weights: pd.Series,
        caps: pd.Series,
        target_total: float,
    ) -> pd.Series:
        """Scale positive weights proportionally to reach ``target_total`` without exceeding ``caps``."""
        w_arr = weights.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        c_arr = caps.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        out = MLStockSelectionStrategy._water_fill_arrays(w_arr, c_arr, target_total)
        return pd.Series(out, index=weights.index, dtype=float)

    @classmethod
    def _redistribute_with_arrays(
        cls,
        weights: np.ndarray,
        caps: np.ndarray,
        target_total: float,
    ) -> np.ndarray:
        """Scale weights proportionally to ``target_total`` while enforcing per-element ``caps``."""
        n = len(weights)
        if not np.isfinite(target_total) or target_total <= 0.0 or n == 0:
            return np.zeros(n, dtype=np.float64)

        active = np.isfinite(weights) & (weights > 0.0)
        if not active.any():
            return np.zeros(n, dtype=np.float64)

        eff_caps = np.where(np.isfinite(caps), np.maximum(caps, 0.0), 0.0)
        active_w = weights[active]
        active_caps = eff_caps[active]
        capped = np.minimum(active_w, active_caps)

        tol = 1e-12
        if float(capped.sum()) <= target_total + tol:
            return cls._water_fill_arrays(weights, eff_caps, target_total)

        # Need to scale down to target_total: first scale proportionally.
        scaled = active_w * (target_total / float(active_w.sum()))
        if (scaled <= active_caps + tol).all():
            out = np.zeros(n, dtype=np.float64)
            out[active] = scaled
            return out

        # Scaling down still leaves some entries above their cap; cap the
        # scaled entries (whose sum is <= target_total) and redistribute the
        # remaining budget proportionally among uncapped entries.
        scaled_capped_full = np.zeros(n, dtype=np.float64)
        scaled_capped_full[active] = np.minimum(scaled, active_caps)
        return cls._water_fill_arrays(scaled_capped_full, eff_caps, target_total)

    @classmethod
    def _redistribute_with_caps(
        cls,
        weights: pd.Series,
        caps: pd.Series,
        target_total: float,
    ) -> pd.Series:
        """Scale weights proportionally to ``target_total`` while enforcing per-element ``caps``."""
        w_arr = weights.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        c_arr = caps.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
        out = cls._redistribute_with_arrays(w_arr, c_arr, target_total)
        return pd.Series(out, index=weights.index, dtype=float)

    def apply_risk_limits(self, weights_df: pd.DataFrame) -> pd.DataFrame:
        """Apply position and sector concentration limits and renormalize.

        Caps the weight of any single stock at ``max_weight_per_stock`` and,
        when a ``sector`` column is present, the aggregate weight of any
        sector at ``max_sector_weight``. Weight freed by a cap is redistributed
        proportionally to the remaining under-cap names/sectors, and the
        portfolio is renormalized so it still sums to 1 whenever the caps are
        feasible. Limits default to the values in
        :class:`~src.config.settings.StrategySettings` and can be overridden
        through ``self.config`` attributes.
        """
        if weights_df is None or len(weights_df) == 0 or 'weight' not in weights_df.columns:
            return weights_df

        raw_stock_cap = float(getattr(self.config, 'max_weight_per_stock', 0.1))
        raw_sector_cap = float(getattr(self.config, 'max_sector_weight', 0.3))
        stock_cap = max(0.0, raw_stock_cap) if np.isfinite(raw_stock_cap) else 0.0
        sector_cap = max(0.0, raw_sector_cap) if np.isfinite(raw_sector_cap) else 0.0
        missing_sector_cap = min(sector_cap, stock_cap)

        weights_df = weights_df.copy()
        weights_arr = pd.to_numeric(weights_df['weight'], errors='coerce').to_numpy(
            dtype=np.float64, na_value=np.nan, copy=False
        )
        # Treat non-finite (+inf, -inf, NaN) and non-positive entries as 0.0.
        weights_arr = np.where(np.isfinite(weights_arr) & (weights_arr > 0.0), weights_arr, 0.0)
        total = float(weights_arr.sum())
        if not np.isfinite(total) or total <= 0.0:
            return weights_df

        # Normalize to 1 so caps are comparable across calls.
        weights_arr = weights_arr / total

        if 'sector' not in weights_df.columns:
            stock_caps_arr = np.full(len(weights_arr), stock_cap, dtype=np.float64)
            weights_df['weight'] = self._redistribute_with_arrays(weights_arr, stock_caps_arr, 1.0)
            return weights_df

        # Two-stage water-filling:
        # 1) Compute feasible sector-level target weights summing to 1 (or the
        #    maximum feasible total), where each sector's cap is
        #    min(max_sector_weight, n_positive_stocks * max_weight_per_stock).
        #    Rows with missing sector are treated as singleton groups capped at
        #    min(max_sector_weight, max_weight_per_stock).
        # 2) Within each group, redistribute its target weight across stocks
        #    subject to max_weight_per_stock.
        missing_sentinel = object()
        sector_series = weights_df['sector']
        group_pos_map: Dict[Any, List[int]] = {}
        for pos, sec in enumerate(sector_series.tolist()):
            key = (missing_sentinel, pos) if pd.isna(sec) else sec
            group_pos_map.setdefault(key, []).append(pos)

        n_groups = len(group_pos_map)
        group_pos_list: List[np.ndarray] = []
        group_weights_arr = np.empty(n_groups, dtype=np.float64)
        group_caps_arr = np.empty(n_groups, dtype=np.float64)

        for gid, (key, pos_list) in enumerate(group_pos_map.items()):
            positions = np.asarray(pos_list, dtype=np.intp)
            group_pos_list.append(positions)
            sec_w = weights_arr[positions]
            group_weights_arr[gid] = float(sec_w.sum())
            if isinstance(key, tuple) and key[0] is missing_sentinel:
                group_caps_arr[gid] = missing_sector_cap
            else:
                n_pos = int((sec_w > 0.0).sum())
                group_caps_arr[gid] = min(sector_cap, n_pos * stock_cap)

        target_group_weights = self._redistribute_with_arrays(
            group_weights_arr, group_caps_arr, 1.0
        )

        final_weights = np.zeros(len(weights_df), dtype=np.float64)
        for gid, positions in enumerate(group_pos_list):
            sec_target = float(target_group_weights[gid])
            sec_caps = np.full(len(positions), stock_cap, dtype=np.float64)
            final_weights[positions] = self._redistribute_with_arrays(
                weights_arr[positions], sec_caps, sec_target
            )

        weights_df['weight'] = final_weights
        return weights_df

    def _compute_min_variance_weights(self, 
                                     selected_gvkeys: List[str], 
                                     price_data: pd.DataFrame,
                                     lookback_periods: int = 8) -> pd.DataFrame:
        """
        计算最小方差权重。
        
        Args:
            selected_gvkeys: 选中的股票列表
            price_data: 价格数据，支持以下格式：
                - 日度数据：包含 ['date', 'tic'/'gvkey', 'close'] 列
                - 季度数据（基本面）：包含 ['datadate', 'gvkey'/'tic', 'adj_close_q'] 列
            lookback_periods: 回溯期数用于计算协方差矩阵
                - 如果是日度数据，建议设置为交易日数（如252）
                - 如果是季度数据，建议设置为季度数（如8，即2年）
            
        Returns:
            包含 ['gvkey', 'weight'] 的 DataFrame
        """
        try:
            if lookback_periods <= 0 or len(selected_gvkeys) == 0:
                return self._compute_equal_weights(selected_gvkeys)

            # 确定股票标识列
            ticker_col = 'gvkey' if 'gvkey' in price_data.columns else ('tic' if 'tic' in price_data.columns else None)
            if ticker_col is None:
                self.logger.warning("价格数据缺少 gvkey/tic 列，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            # 确定日期列和价格列
            if 'datadate' in price_data.columns and 'adj_close_q' in price_data.columns:
                date_col = 'datadate'
                price_col = 'adj_close_q'
                self.logger.info("使用基本面数据中的季度价格（adj_close_q）计算最小方差权重")
            elif 'date' in price_data.columns:
                date_col = 'date'
                price_col = 'close' if 'close' in price_data.columns else ('adj_close' if 'adj_close' in price_data.columns else None)
                if price_col is None:
                    self.logger.warning("价格数据缺少 close/adj_close 列，回退到等权重")
                    return self._compute_equal_weights(selected_gvkeys)
                self.logger.info(f"使用日度价格数据（{price_col}）计算最小方差权重")
            else:
                self.logger.warning("价格数据格式不符合要求，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            # 只抽取所需 3 列并过滤选中股票，避免复制无关列
            selected_set = set(selected_gvkeys)
            sub = price_data[[date_col, ticker_col, price_col]]
            mask_tic = sub[ticker_col].isin(selected_set).to_numpy()
            if not mask_tic.any():
                self.logger.warning("无价格数据，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            raw_dates_col = sub[date_col].iloc[mask_tic]
            if pd.api.types.is_datetime64_any_dtype(raw_dates_col.dtype):
                dt_idx = pd.DatetimeIndex(raw_dates_col)
            else:
                dt_idx = pd.DatetimeIndex(pd.to_datetime(raw_dates_col, format="mixed", errors="coerce"))
            valid_dt = ~dt_idx.isna()
            if not valid_dt.any():
                self.logger.warning("无有效日期价格数据，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            if dt_idx.tz is not None:
                dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
            unit = dt_idx.unit
            dates_i8 = dt_idx.asi8[valid_dt]
            tics_valid = sub[ticker_col].iloc[mask_tic].to_numpy()[valid_dt]
            px_valid = pd.to_numeric(sub[price_col].iloc[mask_tic], errors="coerce").to_numpy(dtype=np.float64, copy=False)[valid_dt]

            # 按时间排序并取最近 lookback_periods 个唯一交易日
            unique_dates = np.unique(dates_i8)
            if len(unique_dates) > lookback_periods:
                cutoff_i8 = unique_dates[-lookback_periods]
                in_win = dates_i8 >= cutoff_i8
                dates_i8 = dates_i8[in_win]
                tics_valid = tics_valid[in_win]
                px_valid = px_valid[in_win]
                n_dates_win = min(len(unique_dates), lookback_periods)
            else:
                n_dates_win = len(unique_dates)

            if n_dates_win < 4:
                # 至少需要 4 个价格点以产生 >=3 个收益率观测期
                self.logger.warning("收益率数据不足，至少需要3期，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            # 透视为宽表（保持 last 顺序：按时间稳定排序后去重保留最后一条）
            order = np.argsort(dates_i8, kind="mergesort")
            win_df = pd.DataFrame(
                {
                    "d": dates_i8[order],
                    "t": tics_valid[order],
                    "p": px_valid[order],
                }
            )
            win_df = win_df.drop_duplicates(subset=["d", "t"], keep="last")
            pivot_prices = win_df.pivot(index="d", columns="t", values="p")

            # 向量化收益率计算（仅在整列全 NaN 时丢弃日期，不因单只新股缺失抹掉历史）
            px_mat = pivot_prices.to_numpy(dtype=np.float64, copy=False)
            ret_mat = np.full_like(px_mat, np.nan)
            prev_px = px_mat[:-1]
            curr_px = px_mat[1:]
            nz = prev_px != 0.0
            np.divide(curr_px - prev_px, prev_px, out=ret_mat[1:], where=nz)

            # 丢弃全 NaN 行，再保留所有行均有有限值的股票列
            non_empty_rows = ~np.isnan(ret_mat[1:]).all(axis=1)
            ret_mat = ret_mat[1:][non_empty_rows]
            if len(ret_mat) < 3:
                self.logger.warning(f"收益率数据不足（{len(ret_mat)}期），至少需要3期，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            complete_col_mask = ~np.isnan(ret_mat).any(axis=0)
            if not complete_col_mask.any():
                self.logger.warning("无完整数据的股票，回退到等权重")
                return self._compute_equal_weights(selected_gvkeys)

            ret_mat = ret_mat[:, complete_col_mask]
            valid_cols = pivot_prices.columns[complete_col_mask].tolist()
            n_assets = len(valid_cols)

            if n_assets == 1:
                opt_weights = np.array([1.0], dtype=np.float64)
                port_var = float(np.var(ret_mat[:, 0], ddof=1))
            else:
                cov_matrix = np.cov(ret_mat, rowvar=False, ddof=1)
                if not np.all(np.isfinite(cov_matrix)):
                    self.logger.warning("协方差矩阵含非有限值，回退到等权重")
                    return self._compute_equal_weights(selected_gvkeys)
                cov_matrix = 0.5 * (cov_matrix + cov_matrix.T)

                # Normalize covariance scale to O(1) for fast, well-conditioned SLSQP convergence
                cov_scale = 1.0 / max(float(np.trace(cov_matrix)), 1e-12)
                cov_scaled = cov_matrix * cov_scale

                def portfolio_variance(weights: np.ndarray) -> float:
                    return float(weights @ cov_scaled @ weights)

                def portfolio_variance_jac(weights: np.ndarray) -> np.ndarray:
                    return 2.0 * (cov_scaled @ weights)

                ones = np.ones(n_assets, dtype=np.float64)
                constraints = {
                    'type': 'eq',
                    'fun': lambda w: float(np.sum(w) - 1.0),
                    'jac': lambda w: ones,
                }
                bounds = tuple((0.0, 1.0) for _ in range(n_assets))
                initial_weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

                result = minimize(
                    portfolio_variance,
                    initial_weights,
                    method='SLSQP',
                    jac=portfolio_variance_jac,
                    bounds=bounds,
                    constraints=constraints,
                    options={'maxiter': 1000, 'ftol': 1e-9},
                )

                if not result.success or not np.all(np.isfinite(result.x)):
                    self.logger.warning(f"最小方差优化失败: {result.message}，回退到等权重")
                    return self._compute_equal_weights(selected_gvkeys)

                opt_weights = np.clip(result.x, 0.0, 1.0)
                port_var = float(opt_weights @ cov_matrix @ opt_weights)

            # 构建权重 DataFrame（保留原始选中顺序中的缺失股票并分配 0 权重）
            valid_set = set(valid_cols)
            missing_gvkeys = [k for k in dict.fromkeys(selected_gvkeys) if k not in valid_set]
            all_gvkeys = valid_cols + missing_gvkeys
            all_weights = np.concatenate([opt_weights, np.zeros(len(missing_gvkeys), dtype=np.float64)])
            total = float(all_weights.sum())
            if total > 0.0:
                all_weights = all_weights / total

            weights_df = pd.DataFrame({'gvkey': all_gvkeys, 'weight': all_weights})
            self.logger.info(f"最小方差权重计算成功，组合方差: {port_var:.6f}")
            return weights_df
            
        except Exception as e:
            self.logger.error(f"最小方差权重计算失败: {e}，回退到等权重")
            return self._compute_equal_weights(selected_gvkeys)
    
    def _compute_equal_weights(self, selected_gvkeys: List[str]) -> pd.DataFrame:
        """
        计算等权重。
        
        Args:
            selected_gvkeys: 选中的股票列表
            
        Returns:
            包含 ['gvkey', 'weight'] 的 DataFrame
        """
        n = len(selected_gvkeys)
        if n == 0:
            return pd.DataFrame(columns=['gvkey', 'weight'])
        
        weight = 1.0 / n
        return pd.DataFrame({
            'gvkey': selected_gvkeys,
            'weight': [weight] * n
        })
    
    def allocate_weights(self, 
                        selected_stocks: pd.DataFrame,
                        method: str = 'equal',
                        price_data: Optional[pd.DataFrame] = None,
                        fundamentals: Optional[pd.DataFrame] = None,
                        **kwargs) -> pd.DataFrame:
        """
        为选中的股票分配权重。
        
        Args:
            selected_stocks: 选中的股票 DataFrame，必须包含 'gvkey' 列，可能包含 'predicted_return' 等列
            method: 权重分配方法，可选 'equal'（等权重）或 'min_variance'（最小方差）
            price_data: 日度价格数据（用于 min_variance 方法），需包含 ['date', 'tic'/'gvkey', 'close']
            fundamentals: 基本面数据（用于 min_variance 方法，优先级高于 price_data），
                         需包含 ['datadate', 'gvkey'/'tic', 'adj_close_q']
            **kwargs: 其他参数
                - lookback_periods: 最小方差方法的回溯期数
                    * 使用季度数据时，默认8（2年）
                    * 使用日度数据时，默认252（1年）
        
        Returns:
            包含 ['gvkey', 'weight', ...] 的 DataFrame，保留 selected_stocks 中的其他列
        """
        if len(selected_stocks) == 0:
            return selected_stocks.copy()
        
        selected_gvkeys = selected_stocks['gvkey'].tolist()
        
        # 根据方法分配权重
        if method == 'min_variance':
            # 优先使用基本面数据中的季度价格
            if fundamentals is not None and len(fundamentals) > 0:
                if 'adj_close_q' in fundamentals.columns:
                    # 使用季度数据，默认回溯8个季度（2年）
                    lookback_periods = kwargs.get('lookback_periods', 8)
                    weights_df = self._compute_min_variance_weights(
                        selected_gvkeys, 
                        fundamentals, 
                        lookback_periods
                    )
                else:
                    self.logger.warning("基本面数据中缺少 adj_close_q 列，尝试使用 price_data")
                    if price_data is None or len(price_data) == 0:
                        self.logger.warning("无可用价格数据，回退到等权重")
                        weights_df = self._compute_equal_weights(selected_gvkeys)
                    else:
                        # 使用日度数据，默认回溯252天（1年）
                        lookback_periods = kwargs.get('lookback_periods', 252)
                        weights_df = self._compute_min_variance_weights(
                            selected_gvkeys, 
                            price_data, 
                            lookback_periods
                        )
            elif price_data is not None and len(price_data) > 0:
                # 使用日度数据，默认回溯252天（1年）
                lookback_periods = kwargs.get('lookback_periods', 252)
                weights_df = self._compute_min_variance_weights(
                    selected_gvkeys, 
                    price_data, 
                    lookback_periods
                )
            else:
                self.logger.warning("min_variance 方法需要价格数据（fundamentals或price_data），回退到等权重")
                weights_df = self._compute_equal_weights(selected_gvkeys)
        elif method == 'equal':
            result = selected_stocks.copy()
            result['weight'] = 1.0 / len(result)
            return result
        else:
            self.logger.warning(f"未知的权重分配方法: {method}，使用等权重")
            result = selected_stocks.copy()
            result['weight'] = 1.0 / len(result)
            return result

        # 合并权重到原始 DataFrame（保持 selected_stocks 行顺序）
        result = selected_stocks.copy()
        result = result.merge(
            weights_df[['gvkey', 'weight']],
            on='gvkey',
            how='left',
            suffixes=('_old', ''),
            sort=False,
        )

        # 如果有旧的 weight 列，删除它
        if 'weight_old' in result.columns:
            result = result.drop(columns=['weight_old'])

        # 填充缺失权重为0
        result['weight'] = result['weight'].fillna(0.0)

        return result


    def _build_candidate_models(self) -> Dict[str, Any]:
        """Build candidate models similar to ml_model.py (rf/gbm, optional xgb/lgbm)."""
        candidates: Dict[str, Any] = {
            'rf': RandomForestRegressor(
                n_estimators=200,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),
            'gbm': GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            ),
        }

        # Optional LightGBM
        try:
            from lightgbm import LGBMRegressor  # type: ignore
            candidates['lgbm'] = LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        except Exception:
            logger.warning("LightGBM not installed, skipping. Please install LightGBM to use this model.")
            pass

        # Optional XGBoost
        try:
            from xgboost import XGBRegressor  # type: ignore
            candidates['xgb'] = XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=0
            )
        except Exception:
            logger.warning("XGBoost not installed, skipping. Please install XGBoost to use this model.")
            pass

        return candidates

    def _infer_price_schema(self, price_data: pd.DataFrame) -> Tuple[str, str, str]:
        """
        根据传入的日度价格数据推断(date_col, ticker_col, px_col)。
        优先使用 adj_close，其次 close/prccd。
        """
        df = price_data
        date_col = 'date' if 'date' in df.columns else ('datadate' if 'datadate' in df.columns else None)
        if date_col is None:
            raise ValueError("price_data 缺少日期列 ['date' 或 'datadate']")

        ticker_col = 'gvkey' if 'gvkey' in df.columns else ('tic' if 'tic' in df.columns else None)
        if ticker_col is None:
            raise ValueError("price_data 缺少股票列 ['gvkey' 或 'tic']")

        if 'adj_close' in df.columns:
            px_col = 'adj_close'
        elif 'close' in df.columns:
            px_col = 'close'
        elif 'prccd' in df.columns:
            px_col = 'prccd'
        else:
            raise ValueError("price_data 缺少价格列 ['adj_close' 或 'close' 或 'prccd']")

        return date_col, ticker_col, px_col

    def _adjust_predictions_by_same_day_gap(
        self,
        pred_df: pd.DataFrame,
        price_data: Optional[pd.DataFrame],
        execution_date: Optional[Any]
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        当日确认模式：用执行日相对前一交易日的已实现收益，来修正 predicted_return。

        new_predicted = predicted_return_raw - realized_return_since_prev

        Args:
            pred_df: 含 ['gvkey','predicted_return'] 的 DataFrame
            price_data: 日度价格数据（需含日期、股票、价格列）
            execution_date: 下单日期（可为 str/datetime）；若为空则不调整

        Returns:
            (adjusted_pred_df, meta)
        """
        meta: Dict[str, Any] = {}
        if price_data is None or len(price_data) == 0:
            self.logger.info("当日模式：无 price_data，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        if execution_date is None:
            self.logger.info("当日模式：未提供 execution_date，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        try:
            date_col, ticker_col, px_col = self._infer_price_schema(price_data)
        except Exception as e:
            self.logger.warning(f"当日模式：价格数据结构无效，跳过调整: {e}")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        # 规范化日期并快速定位执行日与前一交易日（无需先复制全表）
        dt_col = pd.to_datetime(price_data[date_col], format="mixed", errors="coerce")
        dt_idx = pd.DatetimeIndex(dt_col)
        valid_dt = ~dt_idx.isna()
        if not valid_dt.any():
            self.logger.info("当日模式：价格日期不足，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
        unit = dt_idx.unit
        dates_i8 = dt_idx.asi8[valid_dt]

        exec_ts = pd.to_datetime(execution_date, errors="coerce")
        if pd.isna(exec_ts):
            self.logger.info("当日模式：execution_date 无效，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta
        if exec_ts.tzinfo is not None:
            exec_ts = exec_ts.tz_convert("UTC").tz_localize(None)
        exec_i8 = int(np.datetime64(exec_ts.to_datetime64(), unit).astype(np.int64))

        all_trade_i8 = np.unique(dates_i8)
        if len(all_trade_i8) < 2:
            self.logger.info("当日模式：价格日期不足，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        idx = int(np.searchsorted(all_trade_i8, exec_i8, side='right')) - 1
        if idx < 0:
            self.logger.info("当日模式：执行日前无历史价格，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta
        exec_trade_dt = pd.Timestamp(all_trade_i8[idx].view(f"datetime64[{unit}]"))
        prev_idx = idx - 1
        if prev_idx < 0:
            self.logger.info("当日模式：无上一个交易日，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta
        prev_trade_dt = pd.Timestamp(all_trade_i8[prev_idx].view(f"datetime64[{unit}]"))

        # 先按目标两日过滤，再按候选股票过滤（避免扫描全历史）
        two_day_mask = valid_dt & ((dt_idx == prev_trade_dt) | (dt_idx == exec_trade_dt))
        if not two_day_mask.any():
            self.logger.info("当日模式：目标股票在两日内无价格，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        gvkeys = set(pred_df['gvkey'].astype(str).unique().tolist())
        tic_slice = price_data[ticker_col].iloc[two_day_mask].astype(str)
        keep_in_two = tic_slice.isin(gvkeys).to_numpy()
        if not keep_in_two.any():
            self.logger.info("当日模式：目标股票在两日内无价格，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        sub_positions = np.flatnonzero(two_day_mask)[keep_in_two]
        sub = pd.DataFrame(
            {
                date_col: dt_idx[sub_positions],
                ticker_col: price_data[ticker_col].iloc[sub_positions].to_numpy(),
                px_col: pd.to_numeric(price_data[px_col].iloc[sub_positions], errors="coerce").to_numpy(dtype=np.float64, copy=False),
            }
        )

        # 透视两日价格，计算当日相对前一交易日收益
        pivot = sub.pivot_table(index=date_col, columns=ticker_col, values=px_col, aggfunc='last')
        missing_rows = [d for d in (prev_trade_dt, exec_trade_dt) if d not in pivot.index]
        if missing_rows:
            self.logger.info(f"当日模式：缺少价格日期 {missing_rows}，跳过调整")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        try:
            prev_prices = pivot.loc[prev_trade_dt]
            exec_prices = pivot.loc[exec_trade_dt]
            realized = np.where(
                np.isfinite(prev_prices) & np.isfinite(exec_prices) & (prev_prices > 0.0),
                (exec_prices - prev_prices) / np.where(prev_prices > 0.0, prev_prices, 1.0),
                np.nan,
            )
            realized = pd.Series(realized, index=pivot.columns)
        except Exception as e:
            self.logger.info(f"当日模式：计算当日收益失败，跳过调整: {e}")
            meta['confirm_mode'] = 'none'
            return pred_df, meta

        # 合并回预测，并做差得到 gap
        out = pred_df.copy()
        out['predicted_return_raw'] = out['predicted_return']
        # map realized return by gvkey/tic
        realized_by_gvkey = realized
        if 'gvkey' not in pivot.columns.names:
            # columns 是 ticker_col；若 ticker_col 不是 gvkey，需要映射名称
            pass  # 我们直接用 ticker_col 名称
        # 无论 ticker_col 为何，都转成字典映射
        realized_map = {str(k): float(v) if pd.notna(v) else np.nan for k, v in realized.items()}
        out['realized_return_since_prev'] = out['gvkey'].astype(str).map(realized_map)
        out['realized_return_since_prev'] = out['realized_return_since_prev'].fillna(0.0)
        out['predicted_return'] = out['predicted_return_raw'] - out['realized_return_since_prev']

        meta.update({
            'confirm_mode': 'today',
            'execution_date_input': str(pd.to_datetime(execution_date).date()),
            'execution_trade_date': str(pd.to_datetime(exec_trade_dt).date()),
            'prev_trade_date': str(pd.to_datetime(prev_trade_dt).date()),
            'price_field_used': px_col,
            'n_adjusted': int(out['realized_return_since_prev'].ne(0.0).sum()),
        })

        self.logger.info(
            f"当日模式：以 {exec_trade_dt.date()} 对比 {prev_trade_dt.date()} 调整预测，修正 {meta['n_adjusted']} 只"
        )

        return out, meta

    def _extract_supervised_arrays(
        self,
        fundamentals: pd.DataFrame,
        dates_already_parsed: bool = False,
    ) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
        """Vectorized NumPy feature extraction returning (X_arr, cols, valid_mask, y_arr, dates_idx, raw_dates_i8)."""
        if 'y_return' not in fundamentals.columns:
            raise ValueError("'y_return' 缺失，请使用 data_fetcher 获取的真实基本面数据")

        exclude_cols = {
            'gvkey', 'tic', 'gsector', 'datadate', 'y_return',
            'prccd', 'ajexdi', 'adj_close', 'adj_close_q',
        }
        numeric_cols: List[str] = []
        for col, dtype in zip(fundamentals.columns, fundamentals.dtypes):
            if col in exclude_cols:
                continue
            if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
                numeric_cols.append(col)

        if not numeric_cols:
            raise ValueError("未找到可用的数值型特征列")

        arr = fundamentals[numeric_cols].to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col_max = np.nanmax(arr, axis=0)
            col_min = np.nanmin(arr, axis=0)
        non_const = np.isfinite(col_max) & np.isfinite(col_min) & (col_max > col_min)
        if not non_const.any():
            raise ValueError("未找到可用的非常数数值型特征列")

        arr = arr[:, non_const]
        kept_cols = [c for c, keep in zip(numeric_cols, non_const) if keep]

        y_arr = pd.to_numeric(fundamentals['y_return'], errors='coerce').to_numpy(dtype=np.float64, copy=True)
        y_arr[~np.isfinite(y_arr)] = np.nan

        if dates_already_parsed and isinstance(fundamentals['datadate'].dtype, pd.DatetimeTZDtype) or (
            dates_already_parsed and pd.api.types.is_datetime64_any_dtype(fundamentals['datadate'].dtype)
        ):
            dt_idx = pd.DatetimeIndex(fundamentals['datadate'])
        else:
            dt_idx = pd.DatetimeIndex(pd.to_datetime(fundamentals['datadate'], format="mixed", errors="coerce"))
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)

        valid_dt_mask = ~dt_idx.isna().to_numpy() if hasattr(dt_idx.isna(), "to_numpy") else ~np.asarray(dt_idx.isna())
        valid_mask = valid_dt_mask & ~np.isnan(arr).any(axis=1)
        return arr, kept_cols, valid_mask, y_arr, dt_idx, dt_idx.asi8

    def _prepare_supervised_dataset(self, fundamentals: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Prepare X, y, and date index using real fundamentals with forward returns.

        Expects 'y_return' column already computed by data_fetcher.
        Returns X, y, and a pd.Series of dates aligned with X/y (datetime64).
        """
        arr, kept_cols, _, y_arr, dt_idx, _ = self._extract_supervised_arrays(fundamentals)
        X_work = arr.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(X_work, axis=0) if len(X_work) > 0 else np.array([])
        if len(X_work) > 0:
            nan_r, nan_c = np.where(np.isnan(X_work))
            if len(nan_r) > 0:
                X_work[nan_r, nan_c] = medians[nan_c]

        valid_dt = ~dt_idx.isna().to_numpy() if hasattr(dt_idx.isna(), "to_numpy") else ~np.asarray(dt_idx.isna())
        valid_mask = valid_dt & ~np.isnan(X_work).any(axis=1)

        kept_idx = fundamentals.index[valid_mask]
        X = pd.DataFrame(X_work[valid_mask], index=kept_idx, columns=kept_cols)
        y = pd.Series(y_arr[valid_mask], index=kept_idx, name='y_return')
        dates = pd.Series(dt_idx[valid_mask], index=kept_idx, name='datadate')
        return X, y, dates

    def _rolling_train_single_date(
        self,
        fundamentals: pd.DataFrame,
        test_quarters: int = 4,
        _preextracted: Optional[Tuple[np.ndarray, List[str], np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """单次切分（不滚动）在指定 trade_date 进行训练/验证/预测。"""
        arr_all, all_cols, valid_mask, y_all, dt_idx, dates_i8_all = (
            _preextracted
            if _preextracted is not None
            else self._extract_supervised_arrays(fundamentals)
        )

        # Drop 'Unnamed:' columns consistently with previous behavior
        keep_col_idx = [i for i, c in enumerate(all_cols) if not c.startswith('Unnamed:')]
        if not keep_col_idx:
            raise ValueError("未找到可用的特征列")
        arr_clean = arr_all[valid_mask][:, keep_col_idx]
        y_clean = y_all[valid_mask]
        dates_i8 = dates_i8_all[valid_mask]
        gvkeys_all = fundamentals['gvkey'].to_numpy()
        gvkeys_clean = gvkeys_all[valid_mask]

        unique_i8 = np.unique(dates_i8)
        if len(unique_i8) == 0:
            raise ValueError("无可用季度日期")

        unit = dt_idx.unit
        trade_date = pd.Timestamp(unique_i8[-1].view(f"datetime64[{unit}]"))
        i = len(unique_i8) - 1
        if i - test_quarters < 1:
            raise ValueError("历史季度不足：需要至少 1 个训练季度与 test_quarters 个验证季度")

        train_start_i8 = unique_i8[0]
        train_end_excl_i8 = unique_i8[i - test_quarters]
        test_start_i8 = unique_i8[i - test_quarters]
        test_end_excl_i8 = unique_i8[i]
        trade_i8 = unique_i8[i]

        y_valid = ~np.isnan(y_clean)
        train_mask = (dates_i8 >= train_start_i8) & (dates_i8 < train_end_excl_i8) & y_valid
        test_mask = (dates_i8 >= test_start_i8) & (dates_i8 < test_end_excl_i8) & y_valid
        trade_mask = dates_i8 == trade_i8

        n_train = int(np.count_nonzero(train_mask))
        n_trade = int(np.count_nonzero(trade_mask))
        if n_train < 10 or n_trade == 0:
            raise ValueError("训练或交易样本不足")

        X_train = arr_clean[train_mask]
        y_train = y_clean[train_mask]
        X_test = arr_clean[test_mask]
        y_test = y_clean[test_mask]
        X_trade = arr_clean[trade_mask]
        gvkey_trade = gvkeys_clean[trade_mask]

        # Fit imputation medians and StandardScaler strictly on X_train (prevents val/trade leakage)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            train_medians = np.nanmedian(X_train, axis=0)
        train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0)
        if np.isnan(X_train).any():
            X_train = np.where(np.isnan(X_train), train_medians, X_train)
        if len(X_test) > 0 and np.isnan(X_test).any():
            X_test = np.where(np.isnan(X_test), train_medians, X_test)
        if np.isnan(X_trade).any():
            X_trade = np.where(np.isnan(X_trade), train_medians, X_trade)

        candidates = self._build_candidate_models()
        metrics: Dict[str, float] = {}
        preds_trade: Dict[str, np.ndarray] = {}

        scaler = StandardScaler()
        X_train_scaled = np.asarray(scaler.fit_transform(X_train), dtype=np.float64)
        X_test_scaled = np.asarray(scaler.transform(X_test), dtype=np.float64) if len(X_test) > 0 else None
        X_trade_scaled = np.asarray(scaler.transform(X_trade), dtype=np.float64)

        best_name = None
        best_mse = np.inf
        best_model = None

        for name, model in candidates.items():
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"X does not have valid feature names, but .* was fitted with feature names",
                        category=UserWarning,
                    )
                    model.fit(X_train_scaled, y_train)
                    if X_test_scaled is not None and len(y_test) > 0:
                        y_hat = model.predict(X_test_scaled)
                        mse = float(mean_squared_error(y_test, y_hat))
                    else:
                        y_hat = model.predict(X_train_scaled)
                        mse = float(mean_squared_error(y_train, y_hat))
                    metrics[name] = mse

                    trade_pred = model.predict(X_trade_scaled)
                    preds_trade[name] = trade_pred

                    if mse < best_mse:
                        best_mse = mse
                        best_name = name
                        best_model = model
            except Exception as e:
                logger.warning(f"候选模型 {name} 训练失败: {e}")
                continue

        if best_model is None or best_name is None:
            raise RuntimeError("无可用候选模型完成训练")

        predicted_return = preds_trade[best_name]
        pred_df = pd.DataFrame({
            'gvkey': gvkey_trade,
            'predicted_return': predicted_return,
        })

        meta = {
            'trade_date': trade_date,
            'test_window_quarters': test_quarters,
            'model_name': best_name,
            'model_mse': best_mse,
            'all_model_mse': metrics,
        }

        return pred_df, meta

    def _rolling_train_all_date(
        self,
        fundamentals: pd.DataFrame,
        train_quarters: int = 16,
        test_quarters: int = 4,
    ) -> pd.DataFrame:
        """按季度滚动：对每个 trade_date，调用 `_rolling_train_single_date`。"""
        if 'datadate' not in fundamentals.columns:
            raise ValueError("fundamentals 缺少 datadate 列")
        if 'y_return' not in fundamentals.columns:
            raise ValueError("fundamentals 缺少 y_return 列，请先构造标签")

        dt_idx = pd.DatetimeIndex(pd.to_datetime(fundamentals['datadate'], format="mixed", errors="coerce"))
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
        valid_dt = ~dt_idx.isna().to_numpy() if hasattr(dt_idx.isna(), "to_numpy") else ~np.asarray(dt_idx.isna())
        if not valid_dt.any():
            raise ValueError("无可用季度日期")

        unit = dt_idx.unit
        # Sort chronologically once so every rolling window slice is O(log N) searchsorted + zero-scan iloc
        order = np.argsort(dt_idx.asi8, kind="mergesort")
        df = fundamentals.iloc[order].copy()
        df['datadate'] = dt_idx[order]
        dates_i8 = dt_idx.asi8[order]

        unique_i8 = np.unique(dates_i8)
        if len(unique_i8) == 0:
            raise ValueError("无可用季度日期")
        unique_dates = [pd.Timestamp(v.view(f"datetime64[{unit}]")) for v in unique_i8]

        start_i = max(train_quarters + test_quarters, 1)
        if start_i >= len(unique_i8):
            raise ValueError("历史季度不足以进行滚动训练，请增大数据量或减小 test_quarters")

        # Pre-extract feature matrix & masks ONCE across the full sorted fundamentals table
        preextracted_full = self._extract_supervised_arrays(df, dates_already_parsed=True)

        all_preds: List[pd.DataFrame] = []

        for i in range(start_i, len(unique_i8)):
            trade_date = unique_dates[i]
            try:
                window_start_i8 = unique_i8[i - (train_quarters + test_quarters)]
                trade_i8 = unique_i8[i]
                lo = int(np.searchsorted(dates_i8, window_start_i8, side="left"))
                hi = int(np.searchsorted(dates_i8, trade_i8, side="right"))
                sub_df = df.iloc[lo:hi]

                # Slice pre-extracted arrays in O(1) without recomputing feature extraction
                arr_all, all_cols, valid_mask_full, y_all, _, _ = preextracted_full
                pre_sub = (
                    arr_all[lo:hi],
                    all_cols,
                    valid_mask_full[lo:hi],
                    y_all[lo:hi],
                    dt_idx[lo:hi],
                    dates_i8[lo:hi],
                )
                pred_df, meta = self._rolling_train_single_date(
                    fundamentals=sub_df,
                    test_quarters=test_quarters,
                    _preextracted=pre_sub,
                )
            except Exception as e:
                logger.warning(f"trade_date={trade_date.date()} 滚动训练失败: {e}")
                continue

            if pred_df is None or len(pred_df) == 0:
                continue

            pred_df = pred_df.copy()
            pred_df['date'] = trade_date
            pred_df['model_name'] = meta.get('model_name')
            pred_df['model_mse'] = meta.get('model_mse')

            cols = ['date', 'gvkey', 'predicted_return', 'model_name', 'model_mse']
            pred_df = pred_df[[c for c in cols if c in pred_df.columns]]

            all_preds.append(pred_df)

        if not all_preds:
            logger.warning("无任何 trade date 生成有效预测结果")
            return pd.DataFrame(columns=['date', 'gvkey', 'predicted_return'])

        return pd.concat(all_preds, ignore_index=True)

    def generate_weights(self, data: Dict[str, pd.DataFrame],
                        **kwargs) -> StrategyResult:
        """
        Generate portfolio weights using ML predictions.

        Args:
            data: Dictionary containing fundamentals and price data
            **kwargs: Additional parameters

        Returns:
            StrategyResult with ML-based weights
        """
        self.logger.info("Generating ML-based weights")

        # 1) 获取真实基本面数据
        if 'fundamentals' not in data or len(data['fundamentals']) == 0:
            raise ValueError("必须在 data['fundamentals'] 中提供真实基本面数据（需包含 y_return）")
        fundamentals = data['fundamentals'].copy()

        if len(fundamentals) == 0:
            self.logger.warning("无可用基本面数据")
            return StrategyResult(
                strategy_name=self.config.name,
                weights=pd.DataFrame(columns=['gvkey', 'weight']),
                metadata={'error': 'no_fundamentals'}
            )

        # 2) 预测模式：single（默认）或 rolling（滚动所有日期）
        prediction_mode = str(kwargs.get('prediction_mode', 'single')).lower()
        test_quarters = int(kwargs.get('test_quarters', 4))
        train_quarters = int(kwargs.get('train_quarters', 16))

        # 提前获取日度价格数据（供当日模式使用）
        price_data = data.get('prices', None)

        try:
            if prediction_mode == 'rolling':
                preds_all = self._rolling_train_all_date(
                    fundamentals=fundamentals,
                    train_quarters=train_quarters,
                    test_quarters=test_quarters,
                )
                if preds_all is None or len(preds_all) == 0:
                    raise ValueError('rolling 模式未产生任何预测')
            else:
                # 单次（使用数据最后日期）
                pred_df, meta = self._rolling_train_single_date(
                    fundamentals=fundamentals,
                    test_quarters=test_quarters,
                )
                meta['mode'] = 'single'
                # 当日模式：在选股阈值之前，基于当日/最近交易日价格对 predicted_return 做 gap 调整
                confirm_mode = str(kwargs.get('confirm_mode', 'none')).lower()
                execution_date = kwargs.get('execution_date', None)
                if confirm_mode in ('today', 'same_day'):
                    try:
                        pred_df, confirm_meta = self._adjust_predictions_by_same_day_gap(
                            pred_df=pred_df,
                            price_data=price_data,
                            execution_date=execution_date,
                        )
                        meta.update(confirm_meta)
                    except Exception as e:
                        self.logger.warning(f"当日模式调整失败，将使用原始预测: {e}")
        except Exception as e:
            self.logger.error(f"预测失败: {e}")
            return StrategyResult(
                strategy_name=self.config.name,
                weights=pd.DataFrame(columns=['gvkey', 'weight']),
                metadata={'error': f'fit_failed: {e}'}
            )

        # 4) 选股与权重分配
        top_quantile = float(kwargs.get('top_quantile', 0.75))
        weight_method = str(kwargs.get('weight_method', 'equal')).lower()

        if prediction_mode == 'rolling':
            # Pre-parse datadate/prices once when min_variance is used in rolling mode
            # and strictly slice <= dt on each rebalance date to prevent lookahead bias.
            fund_dt_idx = None
            fund_sorted = None
            fund_dates_i8 = None
            price_dt_idx = None
            price_date_col = None
            price_sorted = None
            price_dates_i8 = None
            if weight_method == 'min_variance':
                if fundamentals is not None and 'adj_close_q' in fundamentals.columns and 'datadate' in fundamentals.columns:
                    fund_dt_idx = pd.DatetimeIndex(pd.to_datetime(fundamentals['datadate'], format='mixed', errors='coerce'))
                    if fund_dt_idx.tz is not None:
                        fund_dt_idx = fund_dt_idx.tz_convert('UTC').tz_localize(None)
                    f_ord = np.argsort(fund_dt_idx.asi8, kind='mergesort')
                    fund_sorted = fundamentals.iloc[f_ord]
                    fund_dt_idx = fund_dt_idx[f_ord]
                    fund_dates_i8 = fund_dt_idx.asi8
                if price_data is not None and len(price_data) > 0:
                    price_date_col = 'date' if 'date' in price_data.columns else ('datadate' if 'datadate' in price_data.columns else None)
                    if price_date_col is not None:
                        price_dt_idx = pd.DatetimeIndex(pd.to_datetime(price_data[price_date_col], format='mixed', errors='coerce'))
                        if price_dt_idx.tz is not None:
                            price_dt_idx = price_dt_idx.tz_convert('UTC').tz_localize(None)
                        p_ord = np.argsort(price_dt_idx.asi8, kind='mergesort')
                        price_sorted = price_data.iloc[p_ord]
                        price_dt_idx = price_dt_idx[p_ord]
                        price_dates_i8 = price_dt_idx.asi8

            grouped = preds_all.groupby('date')
            weights_list: List[pd.DataFrame] = []
            per_date_thresholds: Dict[pd.Timestamp, float] = {}

            for dt, g in grouped:
                if g.empty:
                    continue
                thr_raw = g['predicted_return'].quantile(top_quantile)
                thr = max(float(thr_raw), 0.0) if pd.notna(thr_raw) else float('nan')
                per_date_thresholds[dt] = thr
                sel = g[(g['predicted_return'] >= thr) & (g['predicted_return'] > 0)][['gvkey', 'predicted_return']].copy()
                if len(sel) == 0:
                    continue

                # Point-in-time slice for min_variance (eliminates lookahead bias)
                fund_pit = fundamentals
                price_pit = price_data
                if weight_method == 'min_variance':
                    dt_ts = pd.Timestamp(dt)
                    if dt_ts.tzinfo is not None:
                        dt_ts = dt_ts.tz_convert('UTC').tz_localize(None)
                    if fund_sorted is not None and fund_dates_i8 is not None:
                        dt_i8 = int(np.datetime64(dt_ts.to_datetime64(), fund_dt_idx.unit).astype(np.int64))
                        f_hi = int(np.searchsorted(fund_dates_i8, dt_i8, side='right'))
                        fund_pit = fund_sorted.iloc[:f_hi]
                    if price_sorted is not None and price_dates_i8 is not None:
                        dt_i8 = int(np.datetime64(dt_ts.to_datetime64(), price_dt_idx.unit).astype(np.int64))
                        p_hi = int(np.searchsorted(price_dates_i8, dt_i8, side='right'))
                        price_pit = price_sorted.iloc[:p_hi]

                sel = self.allocate_weights(
                    selected_stocks=sel,
                    method=weight_method,
                    fundamentals=fund_pit,
                    price_data=price_pit,
                    **kwargs
                )
                sel['date'] = dt
                sel = self.apply_risk_limits(sel[['gvkey', 'weight', 'predicted_return', 'date']])
                weights_list.append(sel)

            if not weights_list:
                self.logger.warning("rolling 模式下所有日期均无选股")
                return StrategyResult(
                    strategy_name=self.config.name,
                    weights=pd.DataFrame(columns=['gvkey', 'weight', 'predicted_return', 'date']),
                    metadata={'error': 'no_predictions_all_dates', 'mode': 'rolling', 'top_quantile': top_quantile}
                )

            weights_df = pd.concat(weights_list, ignore_index=True)
            meta_out = {
                'mode': 'rolling',
                'test_window_quarters': test_quarters,
                'n_trade_dates': int(weights_df['date'].nunique()),
                'top_quantile': top_quantile,
                'per_date_thresholds': {str(k.date() if hasattr(k, 'date') else k): v for k, v in per_date_thresholds.items()}
            }

            result = StrategyResult(
                strategy_name=self.config.name,
                weights=weights_df[['gvkey', 'weight', 'predicted_return', 'date']],
                metadata=meta_out
            )

            self.logger.info(f"生成 ML 滚动权重，共 {len(weights_df)} 条、覆盖 {meta_out['n_trade_dates']} 个日期")
            return result
        else:
            # 单一日期逻辑（保持原行为）
            if pred_df.empty:
                self.logger.warning("目标日期无可预测股票")
                return StrategyResult(
                    strategy_name=self.config.name,
                    weights=pd.DataFrame(columns=['gvkey', 'weight']),
                    metadata={'error': 'no_predictions', **meta}
                )

            threshold_raw = pred_df['predicted_return'].quantile(top_quantile)
            threshold = max(float(threshold_raw), 0.0) if pd.notna(threshold_raw) else float('nan')
            selected = pred_df[(pred_df['predicted_return'] >= threshold) & (pred_df['predicted_return'] > 0)][['gvkey', 'predicted_return']].copy()

            if len(selected) == 0:
                self.logger.warning("没有股票达到阈值")
                weights_df = pd.DataFrame(columns=['gvkey', 'weight', 'predicted_return'])
            else:
                # 使用新的权重分配函数（优先使用基本面数据中的价格）
                weights_df = self.allocate_weights(
                    selected_stocks=selected,
                    method=weight_method,
                    fundamentals=fundamentals,
                    price_data=price_data,
                    **kwargs
                )
                weights_df['date'] = meta.get('trade_date')

                # 应用风控限制与归一化
                weights_df = self.apply_risk_limits(weights_df)

            result = StrategyResult(
                strategy_name=self.config.name,
                weights=weights_df,
                metadata={
                    'n_selected_stocks': len(weights_df),
                    'selection_threshold': threshold if len(pred_df) > 0 else None,
                    'top_quantile': top_quantile,
                    **meta,
                }
            )

            self.logger.info(f"生成 ML 权重 {len(weights_df)} 只股票")
            return result



class SectorNeutralMLStrategy(MLStockSelectionStrategy):
    """Sector-neutral ML strategy that balances sector exposures."""

    def generate_weights(self, data: Dict[str, pd.DataFrame],
                        target_date: str = None, **kwargs) -> StrategyResult:
        """
        Per-sector training and selection, then merge selections.

        Args:
            data: contains 'fundamentals' with columns including y_return and sector info
            target_date: target quarter for prediction
            **kwargs: train_quarters, test_quarters, top_quantile

        Returns:
            StrategyResult with merged per-sector selections
        """
        self.logger.info("Generating sector ML weights with per-sector training")

        # Validate fundamentals
        if 'fundamentals' not in data or len(data['fundamentals']) == 0:
            raise ValueError("必须在 data['fundamentals'] 中提供真实基本面数据（需包含 y_return）")
        fundamentals = data['fundamentals'].copy()

        # Sector column
        sector_col = 'sector' if 'sector' in fundamentals.columns else ('gsector' if 'gsector' in fundamentals.columns else None)
        if sector_col is None:
            self.logger.warning("No sector/gsector column found. Fallback to base ML selection")
            if target_date is not None:
                kwargs.setdefault('target_date', target_date)
            return super().generate_weights(data, **kwargs)

        # Parse datadate BEFORE target_date filtering (fixes TypeError on string datadate)
        if 'datadate' in fundamentals.columns:
            fundamentals = fundamentals.copy()
            fundamentals['datadate'] = pd.to_datetime(fundamentals['datadate'], format='mixed', errors='coerce')

        if target_date is not None:
            td = pd.to_datetime(target_date, format='mixed')
            fundamentals = fundamentals[fundamentals['datadate'] <= td].copy()

        prediction_mode = str(kwargs.get('prediction_mode', 'single')).lower()
        test_quarters = int(kwargs.get('test_quarters', 4))
        train_quarters = int(kwargs.get('train_quarters', 16))
        top_quantile = float(kwargs.get('top_quantile', 0.75))
        weight_method = str(kwargs.get('weight_method', 'equal')).lower()
        price_data = data.get('prices', None)

        selected_all = []
        per_sector_meta: Dict[str, Any] = {}
        last_trade_date: Any = None

        # Single groupby pass instead of scanning full DataFrame per sector
        sector_groups = {
            s: grp
            for s, grp in fundamentals.groupby(sector_col, sort=False)
            if pd.notna(s)
        }

        for s, sector_df in sector_groups.items():
            if len(sector_df) < 20:
                self.logger.warning(f"Sector {s}: insufficient samples, skip")
                continue
            meta: Dict[str, Any] = {}
            try:
                if prediction_mode == 'rolling':
                    preds_all = self._rolling_train_all_date(
                        fundamentals=sector_df,
                        train_quarters=train_quarters,
                        test_quarters=test_quarters,
                    )
                    if preds_all is None or len(preds_all) == 0:
                        continue
                    pred_df = preds_all[['date', 'gvkey', 'predicted_return']].copy()
                    pred_df['sector'] = s
                    meta = {
                        'mode': 'rolling',
                        'test_window_quarters': test_quarters,
                    }
                else:
                    pred_df, meta = self._rolling_train_single_date(
                        fundamentals=sector_df,
                        test_quarters=test_quarters,
                    )
                    meta['mode'] = 'single'
                    confirm_mode = str(kwargs.get('confirm_mode', 'none')).lower()
                    execution_date = kwargs.get('execution_date', None)
                    if confirm_mode in ('today', 'same_day'):
                        try:
                            pred_df, confirm_meta = self._adjust_predictions_by_same_day_gap(
                                pred_df=pred_df,
                                price_data=price_data,
                                execution_date=execution_date,
                            )
                            meta.update(confirm_meta)
                        except Exception as e:
                            self.logger.warning(f"当日模式（行业）调整失败，使用原始预测: {e}")
            except Exception as e:
                self.logger.warning(f"Sector {s}: rolling training failed: {e}")
                continue

            if pred_df.empty:
                continue

            if prediction_mode == 'rolling':
                grouped_sec = pred_df.groupby('date')
                for dt, g in grouped_sec:
                    thr = g['predicted_return'].quantile(top_quantile)
                    if pd.isna(thr):
                        continue
                    sel = g[g['predicted_return'] >= thr].copy()
                    if len(sel) == 0:
                        continue
                    sel['sector'] = s
                    sel['date'] = dt
                    selected_all.append(sel)
                per_sector_meta[s] = {
                    'n_candidates_total': int(len(pred_df)),
                    'top_quantile': top_quantile,
                }
            else:
                pred_df['sector'] = s
                thr = pred_df['predicted_return'].quantile(top_quantile)
                if pd.isna(thr):
                    continue
                selected = pred_df[pred_df['predicted_return'] >= thr].copy()
                if len(selected) == 0:
                    continue
                if 'date' in pred_df.columns and len(pred_df) > 0:
                    last_trade_date = pred_df['date'].iloc[0]
                elif meta.get('trade_date') is not None:
                    last_trade_date = meta.get('trade_date')
                selected_all.append(selected)
                per_sector_meta[s] = {
                    'model_name': meta.get('model_name'),
                    'model_mse': meta.get('model_mse'),
                    'n_candidates': len(pred_df),
                    'n_selected': len(selected),
                    'threshold': thr,
                }

        if not selected_all:
            self.logger.warning("No sector produced selections")
            return StrategyResult(
                strategy_name=self.config.name,
                weights=pd.DataFrame(columns=['gvkey', 'weight']),
                metadata={'error': 'no_sector_selection'}
            )

        merged = pd.concat(selected_all, ignore_index=True)

        if prediction_mode == 'rolling':
            # Point-in-time pre-sorting for rolling min_variance (prevents lookahead bias)
            fund_dt_idx = None
            fund_sorted = None
            fund_dates_i8 = None
            price_dt_idx = None
            price_date_col = None
            price_sorted = None
            price_dates_i8 = None
            if weight_method == 'min_variance':
                if fundamentals is not None and 'adj_close_q' in fundamentals.columns and 'datadate' in fundamentals.columns:
                    fund_dt_idx = pd.DatetimeIndex(fundamentals['datadate'])
                    if fund_dt_idx.tz is not None:
                        fund_dt_idx = fund_dt_idx.tz_convert('UTC').tz_localize(None)
                    f_ord = np.argsort(fund_dt_idx.asi8, kind='mergesort')
                    fund_sorted = fundamentals.iloc[f_ord]
                    fund_dt_idx = fund_dt_idx[f_ord]
                    fund_dates_i8 = fund_dt_idx.asi8
                if price_data is not None and len(price_data) > 0:
                    price_date_col = 'date' if 'date' in price_data.columns else ('datadate' if 'datadate' in price_data.columns else None)
                    if price_date_col is not None:
                        price_dt_idx = pd.DatetimeIndex(pd.to_datetime(price_data[price_date_col], format='mixed', errors='coerce'))
                        if price_dt_idx.tz is not None:
                            price_dt_idx = price_dt_idx.tz_convert('UTC').tz_localize(None)
                        p_ord = np.argsort(price_dt_idx.asi8, kind='mergesort')
                        price_sorted = price_data.iloc[p_ord]
                        price_dt_idx = price_dt_idx[p_ord]
                        price_dates_i8 = price_dt_idx.asi8

            weights_list = []
            for dt, g in merged.groupby('date'):
                if g.empty:
                    continue
                g = g[['gvkey', 'predicted_return', 'sector']].copy()

                fund_pit = fundamentals
                price_pit = price_data
                if weight_method == 'min_variance':
                    dt_ts = pd.Timestamp(dt)
                    if dt_ts.tzinfo is not None:
                        dt_ts = dt_ts.tz_convert('UTC').tz_localize(None)
                    if fund_sorted is not None and fund_dates_i8 is not None:
                        dt_i8 = int(np.datetime64(dt_ts.to_datetime64(), fund_dt_idx.unit).astype(np.int64))
                        f_hi = int(np.searchsorted(fund_dates_i8, dt_i8, side='right'))
                        fund_pit = fund_sorted.iloc[:f_hi]
                    if price_sorted is not None and price_dates_i8 is not None:
                        dt_i8 = int(np.datetime64(dt_ts.to_datetime64(), price_dt_idx.unit).astype(np.int64))
                        p_hi = int(np.searchsorted(price_dates_i8, dt_i8, side='right'))
                        price_pit = price_sorted.iloc[:p_hi]

                g = self.allocate_weights(
                    selected_stocks=g,
                    method=weight_method,
                    fundamentals=fund_pit,
                    price_data=price_pit,
                    **kwargs
                )
                g['date'] = dt
                g = self.apply_risk_limits(g[['gvkey', 'weight', 'predicted_return', 'sector', 'date']])
                weights_list.append(g)

            if not weights_list:
                return StrategyResult(
                    strategy_name=self.config.name,
                    weights=pd.DataFrame(columns=['gvkey', 'weight', 'predicted_return', 'sector', 'date']),
                    metadata={'error': 'no_sector_selection_all_dates', 'mode': 'rolling'}
                )

            weights_df = pd.concat(weights_list, ignore_index=True)
            result = StrategyResult(
                strategy_name=self.config.name,
                weights=weights_df[['gvkey', 'weight', 'predicted_return', 'sector', 'date']].copy(),
                metadata={
                    'mode': 'rolling',
                    'top_quantile': top_quantile,
                    'n_trade_dates': int(weights_df['date'].nunique()),
                    'per_sector': per_sector_meta,
                }
            )
            self.logger.info(f"Generated sector-merged rolling weights: {len(weights_df)} rows across {result.metadata['n_trade_dates']} dates")
            return result
        else:
            weights_df = merged[['gvkey', 'predicted_return', 'sector']].copy()

            weights_df = self.allocate_weights(
                selected_stocks=weights_df,
                method=weight_method,
                fundamentals=fundamentals,
                price_data=price_data,
                **kwargs
            )
            weights_df['date'] = last_trade_date
            weights_df = weights_df[['gvkey', 'weight', 'predicted_return', 'sector', 'date']]

            weights_df = self.apply_risk_limits(weights_df)

            result = StrategyResult(
                strategy_name=self.config.name,
                weights=weights_df,
                metadata={
                    'n_selected_stocks': len(weights_df),
                    'top_quantile': top_quantile,
                    'trade_date': weights_df['date'].iloc[0] if 'date' in weights_df.columns and len(weights_df) > 0 else None,
                    'per_sector': per_sector_meta,
                }
            )
            self.logger.info(f"Generated sector-merged weights for {len(weights_df)} stocks across {len(per_sector_meta)} sectors")
            return result


if __name__ == "__main__":
    # 使用真实数据进行示例测试
    logging.basicConfig(level=logging.INFO)
    os.makedirs('./data', exist_ok=True)

    # manager = get_data_manager()
    # tickers = fetch_sp500_tickers()
    # # 为了运行速度，仅取前若干只股票
    # # tickers = sorted(tickers)[:10]
    # tickers = tickers[:100]

    # start_date = "2019-01-01"
    # end_date = datetime.now().strftime('%Y-%m-%d')
    # fundamentals = fetch_fundamental_data(tickers, start_date, end_date)

    # fundamentals = pd.read_csv('./data/fundamentals.csv')
    fundamentals = pd.read_csv(r'D:\Projects\FinRL-Trading-old\output_20250712\output_20250712\final_ratios.csv')
    fundamentals['datadate'] = fundamentals['date']
    fundamentals['gvkey'] = fundamentals['tic']

    fundamentals = fundamentals[(fundamentals['datadate'] <= '2025-03-01') & (fundamentals['datadate'] >= '2019-03-01')]
    # 仅保留包含 y_return 的样本
    fundamentals = fundamentals[fundamentals.get('y_return').notna()] if 'y_return' in fundamentals.columns else fundamentals
    
    # fundamentals.to_csv('./data/cache/fundamentals.csv', index=False)

    data_dict = { 'fundamentals': fundamentals }

    # 跨行业版本
    # 单次模式
    config = StrategyConfig(
        name="ML Stock Selection",
        description="Machine learning based stock selection"
    )

    # 以末期季度为目标日期进行训练与预测
    target_date = sorted(pd.to_datetime(fundamentals['datadate']).unique())[-1] if len(fundamentals) else None

    strategy = MLStockSelectionStrategy(config)
    # 单次模式 - 等权重
    result_single = strategy.generate_weights(
        data_dict,
        test_quarters=4,
        top_quantile=0.75,
        prediction_mode='single',
        weight_method='equal'
    )
    print(f"Strategy(single-equal): {result_single.strategy_name}")
    print(f"Selected {len(result_single.weights)} stocks (single)")
    print(result_single.weights.head())
    result_single.weights.to_csv(r'.\data\ml_weights_single.csv', index=False)

    # 单次模式 - 最小方差（使用基本面数据中的 adj_close_q）
    # 注意：基本面数据已包含 adj_close_q 列，无需额外提供价格数据
    result_single_mv = strategy.generate_weights(
        data_dict,
        test_quarters=4,
        top_quantile=0.75,
        prediction_mode='single',
        weight_method='min_variance',
        lookback_periods=8  # 回溯8个季度（2年）
    )
    print(f"\nStrategy(single-min_variance): {result_single_mv.strategy_name}")
    print(f"Selected {len(result_single_mv.weights)} stocks")
    print(result_single_mv.weights.head())
    print(result_single_mv.weights[['gvkey', 'weight']].head(10))
    result_single_mv.weights.to_csv(r'.\data\ml_weights_single_mv.csv', index=False)

    # exit()

    # 滚动模式（多日期）- 等权重
    result_rolling = strategy.generate_weights(
        data_dict,
        test_quarters=4,
        top_quantile=0.75,
        prediction_mode='rolling',
        weight_method='equal'
    )
    print(f"\nStrategy(rolling-equal): {result_rolling.strategy_name}")
    print(f"Rows: {len(result_rolling.weights)}, dates: {result_rolling.weights['date'].nunique() if 'date' in result_rolling.weights.columns else 0}")
    print(result_rolling.weights.head())
    result_rolling.weights.to_csv(r'.\data\ml_weights.csv', index=False)


    # 行业版本（如果有 sector/gsector 信息）
    sector_config = StrategyConfig(
        name="Sector Neutral ML",
        description="Sector-neutral ML strategy"
    )
    sector_strategy = SectorNeutralMLStrategy(sector_config)

    # 行业-单次 - 等权重
    sector_single = sector_strategy.generate_weights(
        data_dict,
        test_quarters=4,
        top_quantile=0.75,
        prediction_mode='single',
        weight_method='equal'
    )
    if len(sector_single.weights) > 0 and ('sector' in sector_single.weights.columns):
        print(f"\nSector-neutral(single-equal) selected {len(sector_single.weights)} stocks")
        print(sector_single.weights.groupby('sector')['weight'].sum())
        sector_single.weights.to_csv(r'.\data\ml_weights_sector_single.csv', index=False)

    # 行业-滚动（多日期）- 等权重
    sector_rolling = sector_strategy.generate_weights(
        data_dict,
        test_quarters=4,
        top_quantile=0.75,
        prediction_mode='rolling',
        weight_method='equal'
    )
    if len(sector_rolling.weights) > 0 and ('sector' in sector_rolling.weights.columns):
        print(f"\nSector-neutral(rolling-equal) rows {len(sector_rolling.weights)}, dates {sector_rolling.weights['date'].nunique() if 'date' in sector_rolling.weights.columns else 0}")
        # 展示每日每行业权重和应为1（按日内归一）
        try:
            print(sector_rolling.weights.groupby(['date','sector'])['weight'].sum().head())
        except Exception:
            pass
        sector_rolling.weights.to_csv(r'.\data\ml_weights_sector.csv', index=False)
    
    # 行业-滚动（多日期）- 最小方差（使用基本面数据中的 adj_close_q）
    sector_rolling_mv = sector_strategy.generate_weights(
        data_dict,
        test_quarters=4,
        top_quantile=0.75,
        prediction_mode='rolling',
        weight_method='min_variance',
        lookback_periods=8  # 回溯8个季度
    )
    if len(sector_rolling_mv.weights) > 0:
        print(f"\nSector-neutral(rolling-min_variance) rows {len(sector_rolling_mv.weights)}, dates {sector_rolling_mv.weights['date'].nunique() if 'date' in sector_rolling_mv.weights.columns else 0}")
        # 展示前几个日期的权重分布
        try:
            first_date = sorted(sector_rolling_mv.weights['date'].unique())[0]
            print(f"\n第一个交易日 {first_date} 的权重分布（前10只）:")
            print(sector_rolling_mv.weights[sector_rolling_mv.weights['date']==first_date][['gvkey', 'weight', 'sector']].head(10))
        except Exception:
            pass
        sector_rolling_mv.weights.to_csv(r'.\data\ml_weights_sector_mv.csv', index=False)
