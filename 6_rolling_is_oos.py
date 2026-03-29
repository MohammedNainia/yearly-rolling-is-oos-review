"""
6_rolling_is_oos.py - Yearly rolling pipeline with filters applied on the IS year.

Logic:
  For each year Y from 2019 to 2025:
    1. IN-SAMPLE = year Y:
       - Backtest every generated branch for the ticker in year Y
       - Apply filters on IS-year metrics:
           Pure Profit % > 0
           Max DD% >= -15
           Time in Market % >= 5
       - Select the best passing branch(es) for the ticker
    2. OOS = year Y+1:
       - Run QS exit backtest on the selected branches

Outputs:
  data/rolling_oos_is_oos.parquet
  data/rolling_trades_is_oos.parquet
  data/rolling_is_trades_is_oos.parquet
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import cpu_count
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
PRICES_DIR = os.path.join(DATA_DIR, "prices")
CONDITIONS_FILE = os.path.join(DATA_DIR, "conditions.parquet")
OUTPUT_FILE = os.environ.get(
    "IS_OOS_OUTPUT_FILE",
    os.path.join(DATA_DIR, "rolling_oos_is_oos_sys_30.parquet"),
)
TRADES_FILE = os.environ.get(
    "IS_OOS_TRADES_FILE",
    os.path.join(DATA_DIR, "rolling_trades_is_oos_sys_30.parquet"),
)
IS_TRADES_FILE = os.environ.get(
    "IS_OOS_IS_TRADES_FILE",
    os.path.join(DATA_DIR, "rolling_is_trades_is_oos_sys_30.parquet"),
)
PROGRESS_FILE = os.environ.get(
    "IS_OOS_PROGRESS_FILE",
    os.path.join(PROJECT_DIR, "output", "is_oos_run_progress.json"),
)

INITIAL_CAPITAL = 50_000.0
SLIPPAGE_BPS = float(os.environ.get("SLIPPAGE_BPS", "0.0"))
IN_SAMPLE_START_YEAR = int(os.environ.get("IS_OOS_IN_SAMPLE_START_YEAR", "2019"))
OOS_END_YEAR = int(os.environ.get("IS_OOS_OOS_END_YEAR", "2026"))
DEFAULT_WORKERS = 1 if os.name == "nt" else max(1, min(2, cpu_count() - 1))
N_WORKERS = max(1, int(os.environ.get("IS_OOS_N_WORKERS", str(DEFAULT_WORKERS))))

SELECTION_METHOD = os.environ.get("SELECTION_METHOD", "max_dd")
MIN_IS_PROFIT_PCT = float(os.environ.get("FILTER_MIN_AVG_PROFIT", "0.000001"))
MIN_TIME_IN_MARKET = float(os.environ.get("FILTER_MIN_TIME_IN_MARKET", "5.0"))
MAX_DD_LIMIT = float(os.environ.get("FILTER_MAX_DD_LIMIT", "-15.0"))
MIN_TIMAR1 = float(os.environ.get("FILTER_MIN_TIMAR1", "0.0"))
PROFIT_TRADES_TOP_N = int(os.environ.get("PROFIT_TRADES_TOP_N", "1"))
MAX_DD_TIMAR_TOP_N = int(os.environ.get("MAX_DD_TIMAR_TOP_N", "25"))

METHOD_ALIASES = {"profit": "profit_pct"}
MULTI_BRANCH_METHODS = {"profit_trades_top3", "dd_trades_top3", "max_dd_is"}


def _read_progress() -> Dict:
    if not os.path.exists(PROGRESS_FILE):
        return {}
    try:
        with open(PROGRESS_FILE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_progress(update: Dict[str, object]) -> None:
    progress = _read_progress()
    progress.update(update)
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    tmp_file = f"{PROGRESS_FILE}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as handle:
        json.dump(progress, handle, indent=2)
    os.replace(tmp_file, PROGRESS_FILE)


def _load_base_module():
    module_path = os.path.join(BASE_DIR, "6_rolling.py")
    spec = importlib.util.spec_from_file_location("yearly_rolling_base6", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load base module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BASE = _load_base_module()
_calc_rsi = _BASE._calc_rsi
build_qs_exit = _BASE.build_qs_exit
has_qs_trade = _BASE.has_qs_trade
run_backtest = _BASE.run_backtest
_timar1_from_metrics = _BASE._timar1_from_metrics
_selection_score = _BASE._selection_score
_profit_trades_score = _BASE._profit_trades_score
_dd_trades_score = _BASE._dd_trades_score


def _canonical_method(method: str) -> str:
    return METHOD_ALIASES.get(method, method)


def _pure_profit_metrics(trades: List[Dict]) -> Tuple[float, float]:
    if not trades:
        return 0.0, 0.0
    capital = INITIAL_CAPITAL
    for trade in trades:
        capital *= 1.0 + (float(trade["pnl_pct"]) / 100.0)
    profit_dollar = capital - INITIAL_CAPITAL
    profit_pct = (capital / INITIAL_CAPITAL - 1.0) * 100.0
    return round(profit_pct, 2), round(profit_dollar, 2)


def _max_dd_tie_sort_values(item: Dict) -> tuple[float, float, float, float]:
    return (
        float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
        float(item.get("pure_profit_pct", 0.0) or 0.0),
        float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
        -float(item.get("condition_order", 0)),
    )


def _sort_candidates(candidates: List[Dict], selection_method: str) -> List[Dict]:
    if not candidates:
        return candidates

    if selection_method in {"max_dd", "max_dd_is"}:
        candidates.sort(key=_max_dd_tie_sort_values, reverse=True)
        return candidates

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
                    float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
                ),
                reverse=True,
            )
        else:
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
        return candidates

    if selection_method == "max_dd_timar":
        candidates.sort(
            key=lambda item: (
                float(item["metrics_in"].get("AVG TIMAR % Per Year", 0.0) or 0.0),
                float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
                float(item["pure_profit_pct"]),
                float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
            ),
            reverse=True,
        )
        candidates = candidates[: max(1, MAX_DD_TIMAR_TOP_N)]
        candidates.sort(
            key=lambda item: (
                float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
                float(item["metrics_in"].get("AVG TIMAR % Per Year", 0.0) or 0.0),
                float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
                float(item["pure_profit_pct"]),
            ),
            reverse=True,
        )
        return candidates

    for candidate in candidates:
        candidate["score"] = _selection_score(candidate["metrics_in"], selection_method)
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    return candidates


def _candidate_sort_key(item: Dict, selection_method: str) -> tuple:
    if selection_method in {"max_dd", "max_dd_is"}:
        return _max_dd_tie_sort_values(item)

    if selection_method == "max_dd_timar":
        return (
            float(item["metrics_in"].get("Max DD%", -9999.0) or -9999.0),
            float(item["metrics_in"].get("AVG TIMAR % Per Year", 0.0) or 0.0),
            float(item["metrics_in"].get("Total Trades", 0.0) or 0.0),
            float(item["pure_profit_pct"]),
        )

    raise ValueError(f"_candidate_sort_key is only supported for deterministic single-branch methods, got {selection_method}")


def _candidate_is_better(candidate: Dict, best_candidate: Dict | None, selection_method: str) -> bool:
    if best_candidate is None:
        return True
    return _candidate_sort_key(candidate, selection_method) > _candidate_sort_key(best_candidate, selection_method)


def _log_selected_rows(ticker_name: str, selected_rows: List[Dict]) -> None:
    if len(selected_rows) == 1:
        row = selected_rows[0]
        print(
            f"  [OK]  {ticker_name} | {row['condition']} | "
            f"IS Profit={row.get('IS Pure Profit %', 'N/A')}% | "
            f"IS TIM={row.get('IS Time in Market %', 'N/A')}%"
        )
    else:
        selected_conditions = ", ".join(row["condition"] for row in selected_rows)
        print(f"  [OK]  {ticker_name} | selected {len(selected_rows)} branches | {selected_conditions}")


def _build_year_arrays(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    dates: np.ndarray,
    years: np.ndarray,
    exits: np.ndarray,
) -> Dict[int, Dict[str, np.ndarray]]:
    year_arrays: Dict[int, Dict[str, np.ndarray]] = {}
    for year in range(IN_SAMPLE_START_YEAR, OOS_END_YEAR + 1):
        year_mask = years == year
        if year_mask.sum() < 2:
            continue
        year_arrays[year] = {
            "close": close[year_mask],
            "high": high[year_mask],
            "low": low[year_mask],
            "dates": dates[year_mask],
            "exits": exits[year_mask],
        }
    return year_arrays


def _run_single_ticker_year(
    ticker: str,
    in_year: int,
    oos_year: int,
    conds_records: List[Dict],
    selection_method: str,
    min_timar1: float,
    rsi_cache: Dict[int, np.ndarray],
    year_arrays: Dict[int, Dict[str, np.ndarray]],
    years: np.ndarray,
) -> tuple[list[Dict], list[Dict], list[Dict]]:
    in_data = year_arrays.get(in_year)
    if in_data is None:
        return [], [], []

    oos_data = year_arrays.get(oos_year)
    in_mask = years == in_year
    oos_mask = years == oos_year

    single_branch_mode = selection_method not in MULTI_BRANCH_METHODS
    best_candidate = None
    candidates = []

    for cond_index, cond in enumerate(conds_records):
        rsi_period = int(cond["rsi_period"])
        threshold = int(cond["threshold"])
        rsi_in = rsi_cache[rsi_period][in_mask]

        if not has_qs_trade(rsi_in, in_data["exits"], threshold):
            continue

        metrics_in, is_trades = run_backtest(
            in_data["close"],
            in_data["high"],
            in_data["dates"],
            rsi_in,
            in_data["exits"],
            threshold,
            ticker=ticker,
            condition=cond["condition"],
            oos_year=in_year,
            low_year=in_data["low"],
        )
        if metrics_in is None:
            continue

        pure_profit_pct, pure_profit_dollar = _pure_profit_metrics(is_trades)
        if pure_profit_pct <= MIN_IS_PROFIT_PCT:
            continue
        if float(metrics_in.get("Time in Market %", 0.0) or 0.0) < MIN_TIME_IN_MARKET:
            continue
        if float(metrics_in.get("Max DD%", -9999.0) or -9999.0) < MAX_DD_LIMIT:
            continue
        if min_timar1 > 0.0 and _timar1_from_metrics(metrics_in) < min_timar1:
            continue

        candidate = {
            "cond": cond,
            "metrics_in": metrics_in,
            "is_trades": is_trades,
            "pure_profit_pct": pure_profit_pct,
            "pure_profit_dollar": pure_profit_dollar,
            "condition_order": cond_index,
            "score": 0.0,
        }

        if single_branch_mode and selection_method in {"max_dd", "max_dd_timar"}:
            if _candidate_is_better(candidate, best_candidate, selection_method):
                best_candidate = candidate
            continue

        candidates.append(candidate)

    if single_branch_mode and selection_method in {"max_dd", "max_dd_timar"}:
        candidates = [best_candidate] if best_candidate is not None else []
    else:
        candidates = _sort_candidates(candidates, selection_method)

    if not candidates:
        return [], [], []

    branch_count = PROFIT_TRADES_TOP_N if selection_method in MULTI_BRANCH_METHODS else 1
    selected_candidates = candidates[: max(1, branch_count)]

    selected_rows = []
    all_oos_trades = []
    all_is_trades = []

    for idx, candidate in enumerate(selected_candidates, start=1):
        selected = candidate["cond"]
        rsi_period = int(selected["rsi_period"])
        threshold = int(selected["threshold"])
        is_metrics = candidate["metrics_in"]
        is_trades = candidate["is_trades"]
        is_pure_profit_pct = candidate["pure_profit_pct"]

        for trade in is_trades:
            trade["is_year"] = in_year
            trade.pop("oos_year", None)

        oos_metrics = None
        oos_trades = []
        oos_pure_profit_pct = None
        if oos_data is not None:
            oos_metrics, oos_trades = run_backtest(
                oos_data["close"],
                oos_data["high"],
                oos_data["dates"],
                rsi_cache[rsi_period][oos_mask],
                oos_data["exits"],
                threshold,
                ticker=ticker,
                condition=selected["condition"],
                oos_year=oos_year,
                low_year=oos_data["low"],
            )
            if oos_metrics is not None:
                oos_pure_profit_pct, _ = _pure_profit_metrics(oos_trades)

        selected_rows.append(
            {
                "in_sample_year": in_year,
                "oos_year": oos_year,
                "ticker": ticker,
                "condition": selected["condition"],
                "rsi_period": selected["rsi_period"],
                "threshold": selected["threshold"],
                "selection_rank": idx,
                "selection_score": round(float(candidate["score"]), 4) if candidate["score"] else None,
                "filter_basis": "is_year",
                "IS Pure Profit %": is_pure_profit_pct,
                **({f"IS {key}": value for key, value in is_metrics.items()}),
                **({"Pure Profit %": oos_pure_profit_pct} if oos_pure_profit_pct is not None else {}),
                **(oos_metrics or {}),
            }
        )
        all_oos_trades.extend(oos_trades)
        all_is_trades.extend(is_trades)

    return selected_rows, all_oos_trades, all_is_trades


def _summarize_ticker_years(selected_rows: List[Dict], oos_trades: List[Dict]) -> List[Dict[str, int]]:
    summaries: List[Dict[str, int]] = []
    oos_trade_counts: Dict[int, int] = {}
    for trade in oos_trades:
        year = int(trade.get("oos_year", 0) or 0)
        oos_trade_counts[year] = oos_trade_counts.get(year, 0) + 1

    for in_year in range(IN_SAMPLE_START_YEAR, OOS_END_YEAR):
        oos_year = in_year + 1
        rows_for_year = [row for row in selected_rows if int(row["in_sample_year"]) == in_year]
        summaries.append(
            {
                "in_year": in_year,
                "oos_year": oos_year,
                "selected_rows": len(rows_for_year),
                "selected_ticker": 1 if rows_for_year else 0,
                "oos_trades": oos_trade_counts.get(oos_year, 0),
            }
        )
    return summaries


def _run_tasks_parallel(tasks: List[tuple]) -> tuple[list[Dict], list[Dict], list[Dict], list[Dict], bool]:
    all_results: List[Dict] = []
    all_trades: List[Dict] = []
    all_is_trades: List[Dict] = []
    all_year_summaries: List[Dict] = []
    pool_broken = False

    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_ticker, task): task[0] for task in tasks}
        for future in as_completed(futures):
            ticker_name = futures[future]
            try:
                ticker, selected_rows, trades, is_trades, year_summaries, error = future.result()
                if error:
                    print(f"  [ERR] {ticker}: {error}")
                    continue
                if not selected_rows:
                    print(f"  [--]  {ticker_name}: no qualifying branch across all years")
                    continue

                all_results.extend(selected_rows)
                all_trades.extend(trades)
                all_is_trades.extend(is_trades)
                all_year_summaries.extend(year_summaries)
                print(
                    f"  [OK]  {ticker_name}: {len(selected_rows)} branch rows, "
                    f"{len(trades)} OOS trades, {len(is_trades)} IS trades"
                )
            except BrokenProcessPool:
                pool_broken = True
                print(f"  [ERR] {ticker_name}: process pool broke. Falling back to single-process mode.")
                break
            except Exception as exc:
                print(f"  [ERR] {ticker_name}: {exc}")

    return all_results, all_trades, all_is_trades, all_year_summaries, pool_broken


def _run_tasks_sequential(tasks: List[tuple]) -> tuple[list[Dict], list[Dict], list[Dict], list[Dict]]:
    all_results: List[Dict] = []
    all_trades: List[Dict] = []
    all_is_trades: List[Dict] = []
    all_year_summaries: List[Dict] = []

    for task in tasks:
        ticker_name = task[0]
        try:
            ticker, selected_rows, trades, is_trades, year_summaries, error = process_ticker(task)
            if error:
                print(f"  [ERR] {ticker}: {error}")
                continue
            if not selected_rows:
                print(f"  [--]  {ticker_name}: no qualifying branch across all years")
                continue

            all_results.extend(selected_rows)
            all_trades.extend(trades)
            all_is_trades.extend(is_trades)
            all_year_summaries.extend(year_summaries)
            print(
                f"  [OK]  {ticker_name}: {len(selected_rows)} branch rows, "
                f"{len(trades)} OOS trades, {len(is_trades)} IS trades"
            )
        except Exception as exc:
            print(f"  [ERR] {ticker_name}: {exc}")

    return all_results, all_trades, all_is_trades, all_year_summaries


def process_ticker(args) -> tuple:
    ticker, conds_records, selection_method, min_timar1 = args

    try:
        path = os.path.join(PRICES_DIR, f"{ticker}.parquet")
        if not os.path.exists(path):
            return ticker, [], [], [], [], None

        required_periods = sorted({int(cond["rsi_period"]) for cond in conds_records})
        columns = ["Date", "Close", "High", "Low", *(f"RSI_{period}" for period in required_periods)]
        try:
            df = pd.read_parquet(path, columns=columns)
        except Exception:
            df = pd.read_parquet(path)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date")
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
            df = df[~df.index.isna()]

        close = df["Close"].values.astype(np.float64)
        high = df["High"].values.astype(np.float64)
        low = df["Low"].values.astype(np.float64)
        dates = df.index.values
        years = df.index.year.values

        rsi_cache = {}
        for period in required_periods:
            col = f"RSI_{period}"
            if col in df.columns:
                rsi_cache[period] = df[col].values.astype(np.float64)
            else:
                rsi_cache[period] = _calc_rsi(close, period)

        exits = build_qs_exit(high, close)
        year_arrays = _build_year_arrays(close, high, low, dates, years, exits)
        all_selected_rows: List[Dict] = []
        all_oos_trades: List[Dict] = []
        all_is_trades: List[Dict] = []

        for in_year in range(IN_SAMPLE_START_YEAR, OOS_END_YEAR):
            oos_year = in_year + 1
            selected_rows, oos_trades, is_trades = _run_single_ticker_year(
                ticker,
                in_year,
                oos_year,
                conds_records,
                selection_method,
                min_timar1,
                rsi_cache,
                year_arrays,
                years,
            )
            all_selected_rows.extend(selected_rows)
            all_oos_trades.extend(oos_trades)
            all_is_trades.extend(is_trades)

        year_summaries = _summarize_ticker_years(all_selected_rows, all_oos_trades)
        gc.collect()
        return ticker, all_selected_rows, all_oos_trades, all_is_trades, year_summaries, None

    except Exception as exc:
        return ticker, [], [], [], [], str(exc)


def main() -> None:
    if not os.path.exists(CONDITIONS_FILE):
        print("conditions.parquet not found. Run 2_generate_conditions.py first.")
        return

    conditions = pd.read_parquet(CONDITIONS_FILE)
    if conditions.empty:
        print("conditions.parquet is empty.")
        return

    if "rsi_period" not in conditions.columns and "period" in conditions.columns:
        conditions = conditions.rename(columns={"period": "rsi_period"})
    if "rsi_period" not in conditions.columns:
        raise KeyError("conditions.parquet must contain either 'rsi_period' or 'period'")
    required_columns = {"ticker", "rsi_period", "threshold", "condition"}
    missing = sorted(required_columns - set(conditions.columns))
    if missing:
        raise KeyError(f"conditions.parquet is missing required columns: {', '.join(missing)}")

    conditions = (
        conditions.sort_values(["ticker", "rsi_period", "threshold"], kind="stable")
        .drop_duplicates(subset=["ticker", "rsi_period", "threshold"])
        .reset_index(drop=True)
    )

    canonical_method = _canonical_method(SELECTION_METHOD)
    by_ticker = {
        ticker: grp[["rsi_period", "threshold", "condition"]].to_dict("records")
        for ticker, grp in conditions.groupby("ticker")
    }
    tickers = sorted(by_ticker.keys())

    print(f"Loaded {len(conditions):,} unique branches from conditions.parquet")
    print(f"Tickers : {len(tickers)}")
    print(f"Workers : {N_WORKERS}")
    print(f"Mode    : {'single-process' if N_WORKERS == 1 else 'process-pool'}")
    print(f"Year Range                : IS {IN_SAMPLE_START_YEAR}-{OOS_END_YEAR - 1} -> OOS {IN_SAMPLE_START_YEAR + 1}-{OOS_END_YEAR}")
    print(f"Selection Method          : {SELECTION_METHOD} -> {canonical_method}")
    print(f"IS Filter Pure Profit %   : > {MIN_IS_PROFIT_PCT}")
    print(f"IS Filter Time in Market  : >= {MIN_TIME_IN_MARKET}%")
    print(f"IS Filter Max DD          : >= {MAX_DD_LIMIT}%")
    print(f"Min TIMAR1                : {MIN_TIMAR1}")
    print(f"Top branches / ticker     : {PROFIT_TRADES_TOP_N}")
    print(f"Slippage                  : {SLIPPAGE_BPS} bps per side")

    all_results: List[Dict] = []
    all_trades: List[Dict] = []
    all_is_trades: List[Dict] = []
    year_totals = {
        in_year: {"selected_tickers": 0, "branch_rows": 0, "oos_trades": 0}
        for in_year in range(IN_SAMPLE_START_YEAR, OOS_END_YEAR)
    }
    tickers_done = 0

    _write_progress(
        {
            "current_step": "6_rolling_is_oos.py",
            "current_step_index": 3,
            "status": "running",
            "tickers_total": len(tickers),
            "tickers_done": 0,
            "tickers_remaining": len(tickers),
            "current_ticker": None,
            "progress_updated_at": pd.Timestamp.now().isoformat(),
        }
    )

    tasks = [
        (ticker, by_ticker.get(ticker, []), canonical_method, MIN_TIMAR1)
        for ticker in tickers
    ]

    run_started_at = time.monotonic()
    if N_WORKERS == 1:
        all_results, all_trades, all_is_trades, all_year_summaries = _run_tasks_sequential(tasks)
    else:
        all_results, all_trades, all_is_trades, all_year_summaries, pool_broken = _run_tasks_parallel(tasks)
        if pool_broken:
            print("  [INFO] Restarting the full pass in single-process mode for stability.")
            all_results, all_trades, all_is_trades, all_year_summaries = _run_tasks_sequential(tasks)

    tickers_done = len(tickers)
    for summary in all_year_summaries:
        in_year = int(summary["in_year"])
        year_totals[in_year]["selected_tickers"] += int(summary["selected_ticker"])
        year_totals[in_year]["branch_rows"] += int(summary["selected_rows"])
        year_totals[in_year]["oos_trades"] += int(summary["oos_trades"])

    for in_year in range(IN_SAMPLE_START_YEAR, OOS_END_YEAR):
        oos_year = in_year + 1
        totals = year_totals[in_year]
        print(
            f"  Year {in_year}->{oos_year}: {totals['selected_tickers']} tickers selected, "
            f"{totals['branch_rows']} branch rows, {totals['oos_trades']} OOS trades"
        )

    _write_progress(
        {
            "tickers_total": len(tickers),
            "tickers_done": tickers_done,
            "tickers_remaining": max(0, len(tickers) - tickers_done),
            "current_ticker": None,
            "elapsed_seconds": round(time.monotonic() - run_started_at, 2),
            "progress_updated_at": pd.Timestamp.now().isoformat(),
        }
    )

    if not all_results:
        print("\nNo results generated.")
        _write_progress(
            {
                "status": "completed",
                "tickers_total": len(tickers),
                "tickers_done": tickers_done,
                "tickers_remaining": max(0, len(tickers) - tickers_done),
                "current_ticker": None,
                "progress_updated_at": pd.Timestamp.now().isoformat(),
            }
        )
        return

    df_out = pd.DataFrame(all_results)
    df_out.to_parquet(OUTPUT_FILE, engine="pyarrow", compression="snappy", index=False)

    if all_trades:
        pd.DataFrame(all_trades).to_parquet(TRADES_FILE, engine="pyarrow", compression="snappy", index=False)
        print(f"Saved {len(all_trades):,} OOS trades -> {TRADES_FILE}")
    if all_is_trades:
        pd.DataFrame(all_is_trades).to_parquet(IS_TRADES_FILE, engine="pyarrow", compression="snappy", index=False)
        print(f"Saved {len(all_is_trades):,} IS trades  -> {IS_TRADES_FILE}")

    print(f"\n{'=' * 60}")
    print(f"Saved {len(df_out):,} rows -> {OUTPUT_FILE}")
    cols = ["in_sample_year", "oos_year", "ticker", "condition", "IS Pure Profit %", "IS Time in Market %", "IS Max DD%"]
    show = [column for column in cols if column in df_out.columns]
    print(df_out[show].head(20).to_string(index=False))
    _write_progress(
        {
            "status": "completed",
            "tickers_total": len(tickers),
            "tickers_done": tickers_done,
            "tickers_remaining": max(0, len(tickers) - tickers_done),
            "current_ticker": None,
            "progress_updated_at": pd.Timestamp.now().isoformat(),
        }
    )


if __name__ == "__main__":
    main()
