"""
6_rolling.py - Yearly Rolling System with QS Exit

Logic:
  For each year Y from 2019 to 2025:
    1. IN-SAMPLE = year Y:
       - For each ticker, pick best branch (lowest Max DD) from filtered_conditions
         that had at least 1 completed QS exit trade during year Y
    2. OOS = year Y+1:
       - Run QS exit backtest on selected branches → compute all metrics

Optimizations:
  - RSI read from parquet (stored by 1_download.py, zero recomputation)
  - Per-ticker indicator cache built once (RSI, QS exit mask, year masks)
  - ProcessPoolExecutor for parallel ticker processing within each year
  - gc.collect() + np.errstate() throughout
  - Workers load their own data (avoids pickling large arrays)

Output: data/rolling_oos.parquet
"""

import os
import gc
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import Optional, List, Dict, Tuple

# === Paths ===
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR   = os.path.dirname(BASE_DIR)
DATA_DIR      = os.path.join(PROJECT_DIR, "data")
PRICES_DIR    = os.path.join(DATA_DIR, "prices")
FILTERED_FILE  = os.path.join(DATA_DIR, "filtered_conditions.parquet")
OUTPUT_FILE    = os.path.join(DATA_DIR, "rolling_oos.parquet")
TRADES_FILE    = os.path.join(DATA_DIR, "rolling_trades.parquet")
IS_TRADES_FILE = os.path.join(DATA_DIR, "rolling_is_trades.parquet")

# === Config ===
INITIAL_CAPITAL      = 50_000.0
SLIPPAGE_BPS         = float(os.environ.get("SLIPPAGE_BPS", "2.0"))  # 2 bps = 0.02%
SLIPPAGE_PCT         = SLIPPAGE_BPS / 10_000.0
IN_SAMPLE_START_YEAR = 2019
OOS_END_YEAR         = 2026
TRADING_DAYS_YEAR    = 252
BARS_PER_DAY         = 1
N_WORKERS            = max(1, cpu_count() - 1)

# Selection method (overridable via environment variables from run_all.py)
#   "max_dd"     — Best by period Max DD (closest to 0) — fastest, no in-sample backtest
#   "calmar"     — Best by Calmar Ratio (annual return / abs(Max DD)) in-sample
#   "profit_pct" — Best by Total Return % in-sample
#   "timar"      — Best by TIMAR (Return% / TIM%) in-sample
#   "timar1"     — Best by TIMAR1 (TIMAR / abs(Max DD)) in-sample
SELECTION_METHOD     = os.environ.get("SELECTION_METHOD",  "dd_trades_top3")
MIN_TIMAR1           = float(os.environ.get("FILTER_MIN_TIMAR1",  "0.0"))
MIN_STEP6_TIME_IN_MARKET = float(os.environ.get("FILTER_STEP6_MIN_TIME_IN_MARKET", "0.0"))
MAX_STEP6_DD_LIMIT   = float(os.environ.get("FILTER_STEP6_MAX_DD_LIMIT", "-100.0"))
MIN_STEP6_TRADES     = int(float(os.environ.get("FILTER_STEP6_MIN_TRADES", "0")))
AVG_TOP3_MAX_DD      = float(os.environ.get("AVG_TOP3_MAX_DD",   "-100.0"))  # -100 = disabled
MIN_AVG_PROFIT       = float(os.environ.get("FILTER_MIN_AVG_PROFIT", "0.45"))
PROFIT_TRADES_TOP_N  = int(os.environ.get("PROFIT_TRADES_TOP_N", "3"))
MAX_DD_TIMAR_TOP_N   = int(os.environ.get("MAX_DD_TIMAR_TOP_N", "25"))


# ─────────────────────────────────────────────
# RSI (Wilder) — fallback if not in parquet
# ─────────────────────────────────────────────

def _calc_rsi(close: np.ndarray, length: int) -> np.ndarray:
    n   = len(close)
    rsi = np.full(n, np.nan)
    if n < length + 1:
        return rsi
    delta  = np.diff(close)
    gains  = np.where(np.isnan(delta), 0.0, np.maximum(delta,  0.0))
    losses = np.where(np.isnan(delta), 0.0, np.maximum(-delta, 0.0))
    alpha  = 1.0 / length
    avg_g  = float(np.nanmean(gains[:length]))
    avg_l  = float(np.nanmean(losses[:length]))
    rsi[length] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(length, n - 1):
        avg_g = alpha * gains[i]  + (1.0 - alpha) * avg_g
        avg_l = alpha * losses[i] + (1.0 - alpha) * avg_l
        rsi[i + 1] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return rsi


# ─────────────────────────────────────────────
# QS Exit mask
# ─────────────────────────────────────────────

def build_qs_exit(high: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_high      = np.empty_like(high)
    prev_high[0]   = np.nan
    prev_high[1:]  = high[:-1]
    return close > prev_high


# ─────────────────────────────────────────────
# Check for completed QS trade in a year (pre-sliced arrays)
# ─────────────────────────────────────────────

def has_qs_trade(rsi_year: np.ndarray, exits_year: np.ndarray, threshold: int) -> bool:
    in_trade = False
    for i in range(1, len(rsi_year)):
        if in_trade:
            if exits_year[i]:
                return True
        else:
            r = rsi_year[i]
            if not np.isnan(r) and r < threshold:
                in_trade = True
    return False


# ─────────────────────────────────────────────
# QS backtest (pre-sliced arrays)
# ─────────────────────────────────────────────

def run_backtest(
    close_year:  np.ndarray,
    high_year:   np.ndarray,
    dates_year:  np.ndarray,
    rsi_year:    np.ndarray,
    exits_year:  np.ndarray,
    threshold:   int,
    ticker:      str = "",
    condition:   str = "",
    oos_year:    int = 0,
    low_year:    np.ndarray | None = None,
) -> tuple:
    """Returns (metrics_dict_or_None, trades_list)."""
    n           = len(close_year)
    capital     = INITIAL_CAPITAL
    in_trade    = False
    entry_idx   = 0
    entry_price = 0.0
    trades      = []
    active_bars = 0

    if low_year is None:
        low_year = close_year

    equity_marks = [INITIAL_CAPITAL]
    capital_at_entry = 0.0

    for i in range(1, n):
        if in_trade:
            active_bars += 1
            low_mark = low_year[i]
            low_pnl = (low_mark - entry_price) / entry_price
            equity_marks.append(capital_at_entry * (1.0 + low_pnl))
            if exits_year[i]:
                xp  = close_year[i] * (1.0 - SLIPPAGE_PCT)
                pnl = (xp - entry_price) / entry_price
                capital *= (1.0 + pnl)
                equity_marks.append(capital)
                trades.append({
                    "oos_year":    oos_year,
                    "ticker":      ticker,
                    "condition":   condition,
                    "entry_date":  pd.Timestamp(dates_year[entry_idx]),
                    "exit_date":   pd.Timestamp(dates_year[i]),
                    "entry_price": entry_price,
                    "exit_price":  xp,
                    "pnl_pct":     pnl * 100.0,
                    "pnl_dollar":  INITIAL_CAPITAL * pnl,
                    "bars_held":   i - entry_idx,
                })
                in_trade = False
                capital_at_entry = 0.0
            else:
                close_mark = close_year[i]
                close_pnl = (close_mark - entry_price) / entry_price
                equity_marks.append(capital_at_entry * (1.0 + close_pnl))
        else:
            r = rsi_year[i]
            if not np.isnan(r) and r < threshold:
                entry_price = close_year[i] * (1.0 + SLIPPAGE_PCT)
                entry_idx   = i
                in_trade    = True
                active_bars += 1
                capital_at_entry = capital
                entry_mark_pnl = (close_year[i] - entry_price) / entry_price
                equity_marks.append(capital_at_entry * (1.0 + entry_mark_pnl))

    if not trades:
        return None, []

    return _compute_metrics(trades, n, active_bars, capital, equity_marks), trades


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def _streak(flags) -> Tuple[int, int]:
    max_t = max_f = cur_t = cur_f = 0
    for v in flags:
        if v:
            cur_t += 1; cur_f = 0
        else:
            cur_f += 1; cur_t = 0
        if cur_t > max_t: max_t = cur_t
        if cur_f > max_f: max_f = cur_f
    return max_t, max_f


def _worst_loss_streak(pnl_dollars: np.ndarray, win_flags, max_loss: int) -> float:
    best = cur_val = 0.0
    cur_len = 0
    for i, w in enumerate(win_flags):
        if not w:
            cur_val += pnl_dollars[i]; cur_len += 1
            if cur_len == max_loss:
                best = min(best, cur_val)
        else:
            cur_val = 0.0; cur_len = 0
    return best


def _period_streaks(trades: List[Dict]) -> Dict:
    df = pd.DataFrame(trades)
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    result = {}
    for label, freq in [("Days", "D"), ("Weeks", "W"), ("Months", "M")]:
        grouped = df.groupby(df["exit_date"].dt.to_period(freq))["pnl_dollar"].sum()
        wins    = (grouped > 0).values
        max_w, max_l = _streak(wins)
        result[f"Max Consec. Winning {label}"] = max_w
        result[f"Max Consec. Losing {label}"]  = max_l
        vals = grouped.values
        cur_val = 0.0; cur_len = 0; worst = 0.0
        for v in vals:
            if v < 0:
                cur_val += v; cur_len += 1
                if cur_len == max_l: worst = min(worst, cur_val)
            else:
                cur_val = 0.0; cur_len = 0
        result[f"Losing {label} Streak $ Loss"] = round(worst, 2)
        result[f"Losing {label} Streak % Loss"] = round(worst / INITIAL_CAPITAL * 100.0, 2)
        result[f"Winning {label}%"] = round(float(wins.mean()) * 100.0, 2) if len(wins) > 0 else 0.0
    return result


def _compute_metrics(
    trades: List[Dict],
    total_bars: int,
    active_bars: int,
    final_cap: float,
    equity_marks: List[float] | None = None,
) -> Dict:
    pnl_pcts    = np.array([t["pnl_pct"]   for t in trades])
    pnl_dollars = np.array([t["pnl_dollar"] for t in trades])
    bars_held   = np.array([t["bars_held"]  for t in trades])
    wins        = pnl_pcts > 0
    losses      = pnl_pcts <= 0

    with np.errstate(invalid="ignore", divide="ignore"):
        if equity_marks:
            eq_arr = np.array(equity_marks, dtype=float)
        else:
            eq    = INITIAL_CAPITAL
            curve = [eq]
            for p in pnl_pcts:
                eq *= 1.0 + p / 100.0
                curve.append(eq)
            eq_arr = np.array(curve)
        peak   = np.maximum.accumulate(eq_arr)
        mdd    = float(np.nanmin((eq_arr - peak) / peak * 100.0))

    num_trades   = len(trades)
    win_count    = int(wins.sum())
    loss_count   = int(losses.sum())
    win_pct      = win_count / num_trades * 100.0

    tim_pct      = active_bars / total_bars * 100.0 if total_bars > 0 else 0.0
    years_approx = total_bars / (TRADING_DAYS_YEAR * BARS_PER_DAY)
    total_pnl_d  = float(final_cap - INITIAL_CAPITAL)
    total_pnl_p  = (final_cap / INITIAL_CAPITAL - 1.0) * 100.0

    with np.errstate(invalid="ignore", divide="ignore"):
        profit_per_year  = total_pnl_d / years_approx if years_approx > 0 else 0.0
        timar_per_year   = (total_pnl_p / years_approx) / (tim_pct / 100.0) \
                           if tim_pct > 0 and years_approx > 0 else 0.0
        months_approx    = total_bars / (BARS_PER_DAY * 21)
        avg_trades_month = num_trades / months_approx if months_approx > 0 else 0.0

    avg_win_d    = float(pnl_dollars[wins].mean())    if win_count  > 0 else 0.0
    avg_loss_d   = float(pnl_dollars[losses].mean())  if loss_count > 0 else 0.0
    gross_profit = float(pnl_dollars[wins].sum())     if win_count  > 0 else 0.0
    gross_loss   = abs(float(pnl_dollars[losses].sum())) if loss_count > 0 else 0.0

    with np.errstate(invalid="ignore", divide="ignore"):
        profit_factor  = gross_profit / gross_loss if gross_loss > 0 else None
        win_loss_ratio = win_count / loss_count    if loss_count > 0 else None
        risk_reward    = abs(avg_win_d / avg_loss_d) if avg_loss_d != 0 else None
        avg_hold_days = float(bars_held.mean())
        sharpe = (pnl_pcts.mean() / pnl_pcts.std()) * np.sqrt(num_trades / years_approx) \
                 if len(pnl_pcts) > 1 and pnl_pcts.std() > 0 and years_approx > 0 else 0.0

    win_flags = wins.tolist()
    max_cw, max_cl = _streak(win_flags)
    worst_d = _worst_loss_streak(pnl_dollars, win_flags, max_cl)
    worst_p = worst_d / INITIAL_CAPITAL * 100.0

    period_st = _period_streaks(trades)

    return {
        "Avg Profit %":                round(float(pnl_pcts.mean()),     2),
        "Median Profit %":             round(float(np.median(pnl_pcts)), 2),
        "Profit $ Per Year":           round(profit_per_year,             2),
        "Avg Profit $":                round(float(pnl_dollars.mean()),   2),
        "Time in Market %":            round(tim_pct,                     2),
        "AVG TIMAR % Per Year":        round(timar_per_year,              2),
        "Max DD%":                     round(mdd,                         2),
        "Total Trades":                num_trades,
        "AVG Trades Per Month":        round(avg_trades_month,            2),
        "Win %":                       round(win_pct,                     2),
        "Risk To Reward Ratio":        round(risk_reward, 4) if risk_reward is not None else None,
        "Avg Win Trade $":             round(avg_win_d,                   2),
        "Avg Losing Trade $":          round(avg_loss_d,                  2),
        "AVG P&L $":                   round(float(pnl_dollars.mean()),   2),
        "AVG P&L %":                   round(float(pnl_pcts.mean()),      2),
        "AVG Hold Period (days)":      round(avg_hold_days,               2),
        "Profit Factor":               round(profit_factor, 4) if profit_factor is not None else None,
        "Total Profitable Trades":     win_count,
        "Win to Loss Ratio":           round(win_loss_ratio, 4) if win_loss_ratio is not None else None,
        "Sharpe Ratio":                round(sharpe,                      4),
        "Max Consec. Losing Trades":   max_cl,
        "Losing Trades Streak $ Loss": round(worst_d,                    2),
        "Losing Trades Streak % Loss": round(worst_p,                    2),
        "Max Consec. Winning Trades":  max_cw,
        "Winning Trades%":             round(win_pct,                     2),
        **period_st,
    }


# ─────────────────────────────────────────────
# Selection helpers
# ─────────────────────────────────────────────

def _timar1_from_metrics(metrics: dict) -> float:
    """TIMAR1 = (AVG TIMAR % Per Year) / abs(Max DD%)."""
    timar = metrics.get("AVG TIMAR % Per Year", 0.0) or 0.0
    mdd   = metrics.get("Max DD%", -1.0) or -1.0
    return timar / abs(mdd) if mdd != 0.0 else 0.0


def _selection_score(metrics: dict, method: str) -> float:
    """Return a sortable score (higher = better) for the given selection method."""
    timar       = metrics.get("AVG TIMAR % Per Year", 0.0) or 0.0
    mdd         = metrics.get("Max DD%", -1.0) or -1.0
    profit_year = metrics.get("Profit $ Per Year", 0.0) or 0.0
    annual_ret  = profit_year / INITIAL_CAPITAL * 100.0
    if method == "calmar":
        return annual_ret / abs(mdd) if mdd != 0.0 else 0.0
    if method == "profit_pct":
        return annual_ret
    if method == "timar":
        return timar
    if method == "timar1":
        return _timar1_from_metrics(metrics)
    if method == "max_dd_timar":
        return timar
    if method == "max_dd_is":
        return float(mdd)
    return 0.0  # fallback


def _profit_trades_score(metrics: dict, max_profit: float, max_trades: float) -> float:
    avg_profit = float(metrics.get("Avg Profit %", 0.0) or 0.0)
    total_trades = float(metrics.get("Total Trades", 0.0) or 0.0)
    profit_ratio = (avg_profit / max_profit) if max_profit > 0.0 else 0.0
    trade_ratio = (total_trades / max_trades) if max_trades > 0.0 else 0.0
    return (profit_ratio ** 2) * trade_ratio * 100.0


def _dd_trades_score(metrics: dict, best_abs_dd: float, max_trades: float) -> float:
    max_dd = float(metrics.get("Max DD%", 0.0) or 0.0)
    total_trades = float(metrics.get("Total Trades", 0.0) or 0.0)
    branch_abs_dd = max(abs(max_dd), 1e-9)
    dd_ratio = (best_abs_dd / branch_abs_dd) if best_abs_dd > 0.0 else 0.0
    trade_ratio = (total_trades / max_trades) if max_trades > 0.0 else 0.0
    return (dd_ratio ** 2) * trade_ratio * 100.0


def _max_dd_profit_value(metrics: dict) -> float:
    return float(metrics.get("Profit $ Per Year", 0.0) or 0.0)


def _max_dd_trade_value(metrics: dict) -> float:
    return float(metrics.get("Total Trades", 0.0) or 0.0)


# ─────────────────────────────────────────────
# Worker: process one ticker for one in-sample year
# (loads own data — avoids pickling large arrays)
# ─────────────────────────────────────────────

def process_ticker_year(args) -> tuple:
    """
    Returns (ticker, in_year, oos_year, selected_rows, oos_trades_list, is_trades_list, error_or_none)
    """
    ticker, in_year, oos_year, conds_records, selection_method, min_timar1, avg_top3_max_dd = args

    try:
        path = os.path.join(PRICES_DIR, f"{ticker}.parquet")
        if not os.path.exists(path):
            return ticker, in_year, oos_year, [], [], [], None

        df = pd.read_parquet(path)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
            df = df[~df.index.isna()]

        close  = df["Close"].values.astype(np.float64)
        high   = df["High"].values.astype(np.float64)
        low    = df["Low"].values.astype(np.float64)
        dates  = df.index.values
        years  = df.index.year.values

        # Read RSI from parquet; fallback compute if missing
        rsi_cache = {}
        for p in range(3, 22):
            col = f"RSI_{p}"
            if col in df.columns:
                rsi_cache[p] = df[col].values.astype(np.float64)
            else:
                rsi_cache[p] = _calc_rsi(close, p)

        # QS exit mask — computed once
        exits = build_qs_exit(high, close)

        # Year masks — computed once
        in_mask  = years == in_year
        oos_mask = years == oos_year

        if in_mask.sum() < 2:
            return ticker, in_year, oos_year, [], [], [], None

        close_in = close[in_mask]
        high_in  = high[in_mask]
        low_in   = low[in_mask]
        dates_in = dates[in_mask]
        exits_in = exits[in_mask]

        # ── Selection ──
        selected_candidates = []

        if selection_method == "max_dd":
            # Fast path with tie-break:
            # 1) best period max_dd
            # 2) highest IS profit
            # 3) highest IS trade count
            # 4) first branch in stable order
            tied_candidates = []
            best_max_dd = None
            for idx, cond in enumerate(conds_records):
                cond_max_dd = float(cond.get("max_dd", -9999.0) or -9999.0)
                if best_max_dd is not None and cond_max_dd < best_max_dd and not np.isclose(cond_max_dd, best_max_dd):
                    break

                rsi_p  = int(cond["rsi_period"])
                thr    = int(cond["threshold"])
                rsi_in = rsi_cache[rsi_p][in_mask]
                if has_qs_trade(rsi_in, exits_in, thr):
                    if best_max_dd is None:
                        best_max_dd = cond_max_dd
                    if np.isclose(cond_max_dd, best_max_dd):
                        tied_candidates.append(
                            {
                                "cond": cond,
                                "rsi_in": rsi_in,
                                "original_index": idx,
                            }
                        )

            if len(tied_candidates) == 1:
                selected_candidates = [{
                    "cond": tied_candidates[0]["cond"],
                    "selection_score": None,
                    "selection_rank": 1,
                }]
            elif tied_candidates:
                ranked_ties = []
                for candidate in tied_candidates:
                    cond = candidate["cond"]
                    m, _ = run_backtest(
                        close_in, high_in, dates_in, candidate["rsi_in"], exits_in, int(cond["threshold"]),
                        ticker=ticker, condition=cond["condition"], oos_year=in_year, low_year=low_in,
                    )
                    if m is None:
                        continue
                    ranked_ties.append(
                        {
                            "cond": cond,
                            "metrics_in": m,
                            "original_index": candidate["original_index"],
                        }
                    )

                if ranked_ties:
                    ranked_ties.sort(
                        key=lambda item: (
                            _max_dd_profit_value(item["metrics_in"]),
                            _max_dd_trade_value(item["metrics_in"]),
                        ),
                        reverse=True,
                    )
                    selected_candidates = [{
                        "cond": ranked_ties[0]["cond"],
                        "selection_score": None,
                        "selection_rank": 1,
                    }]

            # AVG Top-3 Max DD filter: avg of top-3 (best max_dd) must meet threshold
            if selected_candidates and avg_top3_max_dd > -100.0:
                top3_dd = [c["max_dd"] for c in conds_records[:3]]
                if top3_dd and (sum(top3_dd) / len(top3_dd)) < avg_top3_max_dd:
                    selected_candidates = []
        else:
            # Full path: run in-sample backtest on every qualifying branch, rank by metric
            candidates = []
            for cond in conds_records:
                rsi_p  = int(cond["rsi_period"])
                thr    = int(cond["threshold"])
                rsi_in = rsi_cache[rsi_p][in_mask]
                if not has_qs_trade(rsi_in, exits_in, thr):
                    continue
                m, _ = run_backtest(
                    close_in, high_in, dates_in, rsi_in, exits_in, thr,
                    ticker=ticker, condition=cond["condition"], oos_year=in_year, low_year=low_in,
                )
                if m is None:
                    continue
                if MIN_AVG_PROFIT > 0.0 and float(m.get("Avg Profit %", 0.0) or 0.0) < MIN_AVG_PROFIT:
                    continue
                if MIN_STEP6_TIME_IN_MARKET > 0.0 and float(m.get("Time in Market %", 0.0) or 0.0) < MIN_STEP6_TIME_IN_MARKET:
                    continue
                if MAX_STEP6_DD_LIMIT > -100.0 and float(m.get("Max DD%", -9999.0) or -9999.0) < MAX_STEP6_DD_LIMIT:
                    continue
                if MIN_STEP6_TRADES > 0 and int(float(m.get("Total Trades", 0.0) or 0.0)) < MIN_STEP6_TRADES:
                    continue
                if min_timar1 > 0.0 and _timar1_from_metrics(m) < min_timar1:
                    continue
                candidates.append(
                    {
                        "cond": cond,
                        "metrics_in": m,
                        "score": _selection_score(m, selection_method),
                    }
                )
            if candidates:
                if selection_method in {"profit_trades_top3", "dd_trades_top3"}:
                    max_trades = max(float(c["metrics_in"].get("Total Trades", 0.0) or 0.0) for c in candidates)
                if selection_method == "profit_trades_top3":
                    max_profit = max(float(c["metrics_in"].get("Avg Profit %", 0.0) or 0.0) for c in candidates)
                    for candidate in candidates:
                        candidate["score"] = _profit_trades_score(candidate["metrics_in"], max_profit, max_trades)
                    candidates.sort(
                        key=lambda item: (
                            float(item["score"]),
                            float(item["metrics_in"].get("Avg Profit %", 0.0) or 0.0),
                            float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
                            float(item["cond"].get("max_dd", -9999.0) or -9999.0),
                        ),
                        reverse=True,
                    )
                elif selection_method == "dd_trades_top3":
                    best_abs_dd = min(
                        max(abs(float(c["metrics_in"].get("Max DD%", 0.0) or 0.0)), 1e-9)
                        for c in candidates
                    )
                    for candidate in candidates:
                        candidate["score"] = _dd_trades_score(candidate["metrics_in"], best_abs_dd, max_trades)
                    candidates.sort(
                        key=lambda item: (
                            float(item["score"]),
                            -abs(float(item["metrics_in"].get("Max DD%", 0.0) or 0.0)),
                            float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
                            float(item["metrics_in"].get("Avg Profit %", 0.0) or 0.0),
                        ),
                        reverse=True,
                    )
                elif selection_method == "max_dd_timar":
                    candidates.sort(
                        key=lambda item: (
                            float(item["metrics_in"].get("AVG TIMAR % Per Year", 0.0) or 0.0),
                            float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
                            float(item["metrics_in"].get("Avg Profit %", 0.0) or 0.0),
                            float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
                        ),
                        reverse=True,
                    )
                    candidates = candidates[:max(1, MAX_DD_TIMAR_TOP_N)]
                    candidates.sort(
                        key=lambda item: (
                            float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
                            float(item["metrics_in"].get("AVG TIMAR % Per Year", 0.0) or 0.0),
                            float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
                            float(item["metrics_in"].get("Avg Profit %", 0.0) or 0.0),
                        ),
                        reverse=True,
                    )
                elif selection_method == "max_dd_is":
                    candidates.sort(
                        key=lambda item: (
                            float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
                            _max_dd_profit_value(item["metrics_in"]),
                            _max_dd_trade_value(item["metrics_in"]),
                        ),
                        reverse=True,
                    )
                else:
                    candidates.sort(key=lambda item: float(item["score"]), reverse=True)

                multi_branch_methods = {"profit_trades_top3", "dd_trades_top3", "max_dd_is"}

                # AVG Top-3 Max DD filter: avg max_dd of top ranked branches must meet threshold
                if avg_top3_max_dd > -100.0:
                    top_n = PROFIT_TRADES_TOP_N if selection_method in multi_branch_methods else 3
                    top3_dd = [float(c["cond"]["max_dd"]) for c in candidates[:top_n]]
                    if (sum(top3_dd) / len(top3_dd)) < avg_top3_max_dd:
                        candidates = []

                if candidates:
                    if selection_method in multi_branch_methods:
                        selected_candidates = [
                            {
                                "cond": candidate["cond"],
                                "selection_score": float(candidate["score"]),
                                "selection_rank": idx + 1,
                            }
                            for idx, candidate in enumerate(candidates[:PROFIT_TRADES_TOP_N])
                        ]
                    else:
                        selected_candidates = [{
                            "cond": candidates[0]["cond"],
                            "selection_score": float(candidates[0]["score"]),
                            "selection_rank": 1,
                        }]

        if not selected_candidates:
            gc.collect()
            return ticker, in_year, oos_year, [], [], [], None

        # ── OOS backtest ──
        selected_rows = []
        all_trades = []
        all_is_trades = []
        for selected_meta in selected_candidates:
            selected = selected_meta["cond"]
            rsi_p = int(selected["rsi_period"])
            thr = int(selected["threshold"])

            is_metrics, is_trades = run_backtest(
                close_in, high_in, dates_in, rsi_cache[rsi_p][in_mask], exits_in, thr,
                ticker=ticker, condition=selected["condition"], oos_year=in_year, low_year=low_in,
            )
            for trade in is_trades:
                trade["is_year"] = in_year
                trade.pop("oos_year", None)

            metrics, trades = None, []
            if oos_mask.sum() >= 2:
                metrics, trades = run_backtest(
                    close[oos_mask], high[oos_mask], dates[oos_mask],
                    rsi_cache[rsi_p][oos_mask], exits[oos_mask], thr,
                    ticker=ticker, condition=selected["condition"], oos_year=oos_year, low_year=low[oos_mask],
                )

            selected_rows.append(
                {
                    "in_sample_year": in_year,
                    "oos_year": oos_year,
                    "ticker": ticker,
                    "condition": selected["condition"],
                    "rsi_period": selected["rsi_period"],
                    "threshold": selected["threshold"],
                    "in_sample_max_dd": selected["max_dd"],
                    "selection_rank": selected_meta["selection_rank"],
                    "selection_score": round(float(selected_meta["selection_score"]), 4)
                    if selected_meta["selection_score"] is not None else None,
                    **({f"IS {key}": value for key, value in (is_metrics or {}).items()}),
                    **(metrics or {}),
                }
            )
            all_trades.extend(trades)
            all_is_trades.extend(is_trades)

        gc.collect()
        return ticker, in_year, oos_year, selected_rows, all_trades, all_is_trades, None

    except Exception as e:
        return ticker, in_year, oos_year, [], [], [], str(e)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    if not os.path.exists(FILTERED_FILE):
        print("filtered_conditions.parquet not found. Run 5_filter_conditions.py first.")
        return

    if SLIPPAGE_BPS < 0:
        print(f"[ERROR] SLIPPAGE_BPS must be >= 0, got {SLIPPAGE_BPS}")
        return

    filtered = pd.read_parquet(FILTERED_FILE)
    print(f"Loaded {len(filtered):,} filtered conditions")

    tickers = sorted(filtered["ticker"].unique())
    print(f"Tickers : {len(tickers)}")
    print(f"Workers : {N_WORKERS}")

    print(f"Selection Method: {SELECTION_METHOD}  |  Min TIMAR1: {MIN_TIMAR1}")
    if SELECTION_METHOD == "max_dd_timar":
        print(f"TIMAR shortlist size   : {MAX_DD_TIMAR_TOP_N}")
    print(f"Min IS Avg Profit: {MIN_AVG_PROFIT}")
    print(f"Min Step-6 Time in Market: {MIN_STEP6_TIME_IN_MARKET}")
    print(f"Max Step-6 DD Limit      : {MAX_STEP6_DD_LIMIT}"
          + ("  (disabled)" if MAX_STEP6_DD_LIMIT <= -100.0 else ""))
    if SELECTION_METHOD in {"profit_trades_top3", "dd_trades_top3", "max_dd_is"}:
        print(f"Top branches / ticker: {PROFIT_TRADES_TOP_N}")
    print(f"AVG Top3 Max DD : {AVG_TOP3_MAX_DD} %"
          + ("  (disabled)" if AVG_TOP3_MAX_DD <= -100.0 else ""))
    print(f"Slippage: {SLIPPAGE_BPS} bps per side ({SLIPPAGE_PCT * 100:.4f}%)")

    if SELECTION_METHOD == "max_dd":
        # Keep all period rows sorted by best max_dd — worker picks first with a QS trade
        base = filtered.sort_values("max_dd", ascending=False)
    else:
        # For other methods the in-sample backtest does the ranking.
        # Deduplicate so each unique branch is tested exactly once (no period duplication).
        base = (filtered
                .sort_values("max_dd", ascending=False)
                .drop_duplicates(subset=["ticker", "rsi_period", "threshold"]))
        print(f"  Unique branches   : {len(base):,}  (deduped from {len(filtered):,} period rows)")

    by_ticker = {
        t: grp[["rsi_period", "threshold", "condition", "max_dd", "time_in_market"]].to_dict("records")
        for t, grp in base.groupby("ticker")
    }

    all_results = []
    all_trades  = []
    all_is_trades = []

    for in_year in range(IN_SAMPLE_START_YEAR, OOS_END_YEAR):
        oos_year = in_year + 1
        print(f"\n{'='*60}")
        print(f"IN-SAMPLE: {in_year}  ->  OOS: {oos_year}")

        # Build tasks — one per ticker
        tasks = [
            (ticker, in_year, oos_year, by_ticker.get(ticker, []), SELECTION_METHOD, MIN_TIMAR1, AVG_TOP3_MAX_DD)
            for ticker in tickers
        ]

        year_results = []
        year_trades  = []
        with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
            futures = {executor.submit(process_ticker_year, t): t[0] for t in tasks}
            for future in as_completed(futures):
                ticker_name = futures[future]
                try:
                    t, iy, oy, selected_rows, trades, is_trades, error = future.result()

                    if error:
                        print(f"  [ERR] {t}: {error}")
                        continue

                    if not selected_rows:
                        print(f"  [--]  {t}: no qualifying branch")
                        continue

                    year_results.extend(selected_rows)
                    year_trades.extend(trades)
                    all_is_trades.extend(is_trades)

                    if len(selected_rows) == 1:
                        row = selected_rows[0]
                        if row.get("Total Trades") is not None:
                            print(f"  [OK]  {t} | {row['condition']} | "
                                  f"Trades={row.get('Total Trades',0)}  "
                                  f"MaxDD={row.get('Max DD%','N/A')}%  "
                                  f"Win={row.get('Win %','N/A')}%")
                        else:
                            print(f"  [OK]  {t} | {row['condition']} | No OOS trades in {oy}")
                    else:
                        selected_conditions = ", ".join(str(row["condition"]) for row in selected_rows[:PROFIT_TRADES_TOP_N])
                        print(f"  [OK]  {t} | selected {len(selected_rows)} branches | {selected_conditions}")

                except Exception as e:
                    print(f"  [ERR] {ticker_name}: {e}")

        all_results.extend(year_results)
        all_trades.extend(year_trades)
        year_ticker_count = len({(row["ticker"]) for row in year_results})
        print(f"  Year {in_year}: {year_ticker_count} tickers selected, {len(year_results)} branch rows, {len(year_trades)} trades")
        gc.collect()

    if not all_results:
        print("\nNo results generated.")
        return

    df_out = pd.DataFrame(all_results)
    df_out.to_parquet(OUTPUT_FILE, engine="pyarrow", compression="snappy", index=False)

    if all_trades:
        df_trades = pd.DataFrame(all_trades)
        df_trades.to_parquet(TRADES_FILE, engine="pyarrow", compression="snappy", index=False)
        print(f"Saved {len(df_trades):,} trades  -> {TRADES_FILE}")
    if all_is_trades:
        df_is_trades = pd.DataFrame(all_is_trades)
        df_is_trades.to_parquet(IS_TRADES_FILE, engine="pyarrow", compression="snappy", index=False)
        print(f"Saved {len(df_is_trades):,} IS trades  -> {IS_TRADES_FILE}")

    print(f"\n{'='*60}")
    print(f"Saved {len(df_out):,} rows -> {OUTPUT_FILE}")
    cols = ["in_sample_year", "oos_year", "ticker", "condition", "Max DD%", "Win %", "Total Trades"]
    show = [c for c in cols if c in df_out.columns]
    print(df_out[show].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
